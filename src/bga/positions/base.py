"""Layer 6 (positions): shared projection and path-smoothing helpers.

Output per sequence:
    {
        "tracks": {"<track_id>": [[frame, x_m, y_m], ...]},
        "foot_px": {"<track_id>": [[frame, fx, fy], ...]},
        "court_m": [28.0, 15.0],
        "paths_left_uncleaned": 0,
    }

Coordinates are in metres on the FIBA court ``[0..28] x [0..15]``. ``foot_px`` records the raw image ground
point (pixels) that was projected on each observed frame; backends with airborne detection also include
``"airborne": {"<track_id>": [frame, ...]}``.

"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from bga.stage import Backend as PositionsBackend  # noqa: F401  # re-exported: the positions layer's backend protocol
from bga.stage import Sequence

#: FIBA court dimensions in metres (CourtConfiguration(League.FIBA) / 100).
COURT_M: list[float] = [28.0, 15.0]
#: Minimum projective homogeneous weight ``w`` before a point is treated as singular (on/behind the horizon).
MIN_W: float = 1e-6


def active_tracks(upstream: dict[str, dict[str, Any]]) -> dict[str, list]:
    """Return the per-frame track rows from ``link`` when configured, falling back to ``track``.

    Args:
        upstream: Upstream layer outputs for one sequence.

    Returns:
        Mapping from frame string to list of track rows ``[tid, x1, y1, x2, y2, conf, cls, det_idx]``.

    Examples:
        >>> active_tracks({"track": {"frames": {"0": [[1]]}}})
        {'0': [[1]]}
        >>> active_tracks({"track": {"frames": {"0": [[1]]}}, "link": {"frames": {"0": [[2]]}}})
        {'0': [[2]]}

    """
    return (upstream.get("link") or upstream["track"])["frames"]


def court_scale(court_out: dict[str, Any]) -> float:
    """Scale factor from court homography units to metres (all built-in court backends output centimetres)."""
    return 1.0 if court_out.get("units") == "m" else 0.01


def project(homography: list[list[float]] | np.ndarray, pts: np.ndarray, *, min_w: float = MIN_W) -> np.ndarray:
    """Map ``(N, 2)`` image points through a 3x3 homography, returning ``NaN`` on ``w <= min_w`` singularities.

    Args:
        homography: 3x3 matrix mapping image pixels to court coordinates.
        pts: ``(N, 2)`` array of image points.
        min_w: Minimum positive homogeneous denominator ``w`` accepted; points on or behind the camera horizon
            (``w <= min_w`` or non-finite) yield ``[nan, nan]`` instead of ``Inf`` or sign-flipped coordinates.

    Returns:
        ``(N, 2)`` array of projected points in the homography's target units, with ``NaN`` for singular points.

    Examples:
        >>> project([[2, 0, 10], [0, 2, 20], [0, 0, 1]], np.array([[1.0, 2.0]])).tolist()
        [[12.0, 24.0]]
        >>> bool(np.all(np.isnan(project([[1, 0, 0], [0, 1, 0], [0, 0, 0]], np.array([[1.0, 2.0]])))))
        True

    """
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(arr) == 0:
        return np.empty((0, 2), dtype=np.float64)
    p = np.c_[arr, np.ones(len(arr), dtype=np.float64)] @ np.asarray(homography, dtype=np.float64).T
    w = p[:, 2:3]
    out = np.full((len(arr), 2), np.nan, dtype=np.float64)
    ok = np.isfinite(w[:, 0]) & (w[:, 0] > min_w) & np.all(np.isfinite(p[:, :2]), axis=1)
    if np.any(ok):
        out[ok] = p[ok, :2] / w[ok]
    return out


def _mad(x: np.ndarray) -> float:
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)))


def _runs(bool_arr: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(bool_arr)
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    return [(int(g[0]), int(g[-1])) for g in np.split(idx, splits)]


def _linear_interp_1d(y: np.ndarray) -> np.ndarray:
    out = y.copy()
    isnan = np.isnan(out)
    if isnan.all():
        return out
    first = np.flatnonzero(~isnan)
    if first.size:
        out[: first[0]] = out[first[0]]
        out[first[-1] + 1 :] = out[first[-1]]
    isnan = np.isnan(out)
    if isnan.any():
        x = np.arange(out.shape[0])
        out[isnan] = np.interp(x[isnan], x[~isnan], out[~isnan])
    return out


def _savgol_safe(y: np.ndarray, window: int, poly: int) -> np.ndarray:
    y = y.astype(float)
    n = y.shape[0]
    win = min(window, n if n % 2 == 1 else n - 1)
    if win < poly + 2:
        k = min(5, n)
        if k < 2:
            return y
        pad = k // 2
        ypad = np.pad(y, (pad, pad), mode="edge")
        return np.convolve(ypad, np.ones(k) / k, mode="valid")
    return savgol_filter(y, window_length=win, polyorder=poly, mode="interp")


def _clean_path_1track(
    path: np.ndarray,
    *,
    jump_sigma: float = 5.0,
    min_jump_dist: float = 0.7,
    max_jump_run: int = 6,
    pad_around_runs: int = 1,
    smooth_window: int = 9,
    smooth_poly: int = 2,
) -> np.ndarray:
    """Outlier removal + linear gap interpolation + Savitzky-Golay smoothing for one ``(T, 2)`` path."""
    t_len = path.shape[0]
    traj = path.astype(float).copy()
    diffs = np.diff(traj, axis=0)
    speed = np.linalg.norm(diffs, axis=1)
    if speed.size == 0 or not np.any(np.isfinite(speed)):
        return traj
    finite = speed[np.isfinite(speed)]
    med = float(np.median(finite))
    scale = max(_mad(finite), 1e-6)
    jump_mask = (speed > (med + jump_sigma * scale)) & (speed > min_jump_dist)
    remove = np.zeros(t_len, dtype=bool)
    for s, e in _runs(jump_mask):
        if e - s + 1 <= max_jump_run:
            remove[max(0, s - pad_around_runs) : min(t_len, e + 2 + pad_around_runs)] = True
    if not remove.any():
        for d in range(2):
            traj[:, d] = _savgol_safe(traj[:, d], smooth_window, smooth_poly)
        return traj
    if remove.all():
        raise ValueError("all frames flagged as jumps")
    traj[remove, :] = np.nan
    for d in range(2):
        traj[:, d] = _linear_interp_1d(traj[:, d])
        traj[:, d] = _savgol_safe(traj[:, d], smooth_window, smooth_poly)
    return traj


def clean_track_paths(
    seq: Sequence,
    xy: np.ndarray,
    ids: list[int],
    *,
    clean: bool,
    smooth_window: int,
    min_jump_m: float,
) -> tuple[dict[str, list[list[float]]], int]:
    """Interpolate gaps inside each track's valid span and optionally apply jump removal and smoothing.

    Args:
        seq: Sequence whose ``frames`` align with axis 0 of ``xy``.
        xy: ``(T, K, 2)`` array of raw court coordinates in metres, ``NaN`` where absent or unmapped.
        ids: Length-``K`` sorted list of track ids matching axis 1 of ``xy``.
        clean: Whether to apply jump removal and Savitzky-Golay smoothing.
        smooth_window: Savitzky-Golay / rolling window length.
        min_jump_m: Minimum jump distance in metres flagged for removal.

    Returns:
        Tuple ``(tracks, paths_left_uncleaned)`` where ``tracks`` maps ``str(tid)`` to ``[[frame, x_m, y_m], ...]``.

    Examples:
        >>> seq = Sequence("s", "c", "v.mp4", 0, [0, 5, 10], 50.0)
        >>> xy = np.array([[[1.0, 2.0]], [[np.nan, np.nan]], [[3.0, 4.0]]])
        >>> tracks, bad = clean_track_paths(seq, xy, [7], clean=False, smooth_window=9, min_jump_m=0.7)
        >>> tracks["7"], bad
        ([[0, 1.0, 2.0], [5, 2.0, 3.0], [10, 3.0, 4.0]], 0)

    """
    if not ids:
        return {}, 0
    tracks_out: dict[str, list[list[float]]] = {}
    uncleaned = 0
    for j, tid in enumerate(ids):
        seen = np.where(np.isfinite(xy[:, j, 0]) & np.isfinite(xy[:, j, 1]))[0]
        if len(seen) == 0:
            continue
        span = np.arange(seen[0], seen[-1] + 1)
        path = np.column_stack([np.interp(span, seen, xy[seen, j, c]) for c in (0, 1)])
        if clean and len(path) >= smooth_window:
            try:
                path = _clean_path_1track(path, min_jump_dist=min_jump_m, smooth_window=smooth_window)
            except (ValueError, IndexError):
                uncleaned += 1
        tracks_out[str(tid)] = [
            [seq.frames[k], round(float(path[n, 0]), 3), round(float(path[n, 1]), 3)]
            for n, k in enumerate(span)
            if np.isfinite(path[n, 0]) and np.isfinite(path[n, 1])
        ]
    return tracks_out, uncleaned
