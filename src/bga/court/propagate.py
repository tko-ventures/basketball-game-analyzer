"""Court projection helpers: signed image/court transforms, court floor masks, and landmark visibility.

Homographies are named ``hom`` (image pixels to court centimetres) in code; ``H`` in prose.

"""

from __future__ import annotations

import cv2
import numpy as np

#: FIBA court length and width in centimetres.
COURT_CM = (2800.0, 1500.0)


def court_to_image(hom: np.ndarray, floor_px: tuple[float, float] = (960.0, 648.0)) -> np.ndarray:
    """Invert an image->court homography, signed so that court points in front of the camera have w > 0.

    A homography and its negative are the same map, but "w > 0" is how a point in front of the camera
    is told from one behind it. Normalising H to h33 = 1 flips the sign whenever the image origin lies
    above the floor's horizon (stands, roof). The sign is fixed at ``floor_px``, an image point on the
    floor (default: below the centre of a 1920x1080 frame), not at a court point: from a low or
    baseline camera part of the court is behind the camera. The labeller page does the same.

    Args:
        hom: image->court homography (3x3, pixels to centimetres).
        floor_px: an image point known to lie on the floor.

    Returns:
        The court->image homography (3x3).

    Examples:
        >>> hom = np.diag([2.0, 2.0, 1.0])
        >>> court_to_image(hom) @ [1400.0, 750.0, 1.0]
        array([700., 375.,   1.])
        >>> court_to_image(-hom) @ [1400.0, 750.0, 1.0]
        array([700., 375.,   1.])

    """
    hom = np.asarray(hom, dtype=np.float64)
    inv = np.linalg.inv(hom)
    if (hom @ [floor_px[0], floor_px[1], 1.0])[2] < 0:
        inv = -inv
    norm3 = float(np.linalg.norm(inv[2]))
    return inv / norm3 if norm3 > 0.0 else inv


def court_mask(hom: np.ndarray, shape: tuple[int, int], margin_cm: float = -50.0) -> np.ndarray:
    """Mask the image pixels that lie inside the court rectangle under an image->court homography.

    Args:
        hom: image->court homography (3x3).
        shape: image ``(height, width)``.
        margin_cm: grows the court rectangle by this much; the negative default keeps clear of ad boards.

    Returns:
        A ``uint8`` mask of ``shape``, 255 inside the court and 0 elsewhere.

    Examples:
        >>> mask = court_mask(np.diag([10.0, 10.0, 1.0]), (150, 280))
        >>> mask.shape, int(mask[75, 140]), int(mask[2, 2])
        ((150, 280), 255, 0)

    """
    length, width = COURT_CM
    if length + 2.0 * margin_cm <= 0.0 or width + 2.0 * margin_cm <= 0.0:
        return np.zeros(shape, np.uint8)
    to_img = court_to_image(hom, (shape[1] / 2, shape[0] * 0.6))
    corners = np.array(
        [
            [-margin_cm, -margin_cm],
            [length + margin_cm, -margin_cm],
            [length + margin_cm, width + margin_cm],
            [-margin_cm, width + margin_cm],
        ],
        dtype=np.float64,
    )
    # Subdivide the outline so a court edge behind the camera does not fold the polygon.
    pts = [
        a + (b - a) * t
        for a, b in zip(corners, np.roll(corners, -1, axis=0), strict=True)
        for t in np.linspace(0, 1, 20, endpoint=False)
    ]
    with np.errstate(all="ignore"):
        p = np.c_[np.array(pts), np.ones(len(pts))] @ to_img.T
        keep = np.isfinite(p[:, 2]) & (p[:, 2] > 1e-9) & np.all(np.isfinite(p[:, :2]), axis=1)
        q = p[keep, :2] / p[keep, 2:3]
    q = q[np.all(np.isfinite(q), axis=1)]
    # a court partly behind the camera reaches far out of the frame: clip before converting
    poly = np.clip(q, -1e5, 1e5).astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(mask, [cv2.convexHull(poly)], 255)
    return mask


def landmarks(hom: np.ndarray, vertices: np.ndarray, wh: tuple[int, int], margin: int = 0) -> list[list[float]]:
    """Project court vertices into the image and flag which are in the frame.

    Args:
        hom: image->court homography (3x3).
        vertices: court points in centimetres, shape ``(n, 2)``.
        wh: image ``(width, height)``.
        margin: pixels beyond the frame edge that still count as inside.

    Returns:
        ``[x, y, visibility]`` per vertex: visibility 2 inside the frame, 0 outside; ``[0.0, 0.0, 0]`` behind the
        camera.

    Examples:
        >>> landmarks(np.diag([10.0, 10.0, 1.0]), np.array([[0.0, 0.0], [1400.0, 750.0], [5000.0, 0.0]]), (280, 150))
        [[0.0, 0.0, 2], [140.0, 75.0, 2], [500.0, 0.0, 0]]

    """
    to_img = court_to_image(hom, (wh[0] / 2, wh[1] * 0.6))
    with np.errstate(all="ignore"):
        p = np.c_[vertices, np.ones(len(vertices))] @ to_img.T
    out = []
    for x, y, w in p:
        if not (np.isfinite(w) and w > 1e-9 and np.isfinite(x) and np.isfinite(y)):
            out.append([0.0, 0.0, 0])
            continue
        qx, qy = x / w, y / w
        if not (np.isfinite(qx) and np.isfinite(qy)):
            out.append([0.0, 0.0, 0])
            continue
        vis = 2 if -margin <= qx < wh[0] + margin and -margin <= qy < wh[1] + margin else 0
        out.append([round(float(qx), 1), round(float(qy), 1), vis])
    return out
