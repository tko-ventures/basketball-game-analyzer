"""Shot-cut detector ``hist_diff`` (layer 0 default), lifted from the prior labeller's ``ShotJobs``.

A cut is a mean pixel change far above a 25-frame rolling median baseline (same-court cuts
barely move the colour histogram), or a very large HSV histogram jump (court to crowd or
graphics). Shots shorter than ``min_len_s`` are merged into the previous one.

"""

from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

#: HSV histogram Bhattacharyya distance; twice this alone marks a cut.
DEFAULT_THRESHOLD = 0.25
#: Shortest shot in seconds; a cut sooner after the previous one is ignored.
DEFAULT_MIN_LEN_S = 0.4


class ShotCutDetector:
    """Streaming detector: feed frames in order, read ``cuts`` (frame indices that start a shot).

    Examples:
        >>> red, blue = np.full((54, 96, 3), (0, 0, 255), np.uint8), np.full((54, 96, 3), (255, 0, 0), np.uint8)
        >>> det = ShotCutDetector(fps=25)
        >>> for frame in [red] * 12 + [blue] * 5 + [red] * 12:
        ...     det.update(frame)
        >>> det.cuts
        [0, 12]

    """

    def __init__(self, fps: float, threshold: float = DEFAULT_THRESHOLD, min_len_s: float = DEFAULT_MIN_LEN_S) -> None:
        """Start an empty detector; frame 0 always starts a shot.

        Args:
            fps: Frame rate of the video, to turn ``min_len_s`` into frames.
            threshold: Histogram distance scale; a distance above twice this is a cut on its own.
            min_len_s: Shortest shot in seconds.

        """
        safe_fps = fps if math.isfinite(fps) and fps > 0 else 25.0
        self.threshold = threshold
        self.min_len = max(1, int(min_len_s * safe_fps))
        self.cuts = [0]
        self.n = 0
        self._prev_hist = None
        self._prev_gray = None
        self._recent: deque[float] = deque(maxlen=25)

    def update(self, frame_bgr: np.ndarray) -> None:
        """Feed the next frame and record a cut if it starts a new shot.

        Args:
            frame_bgr: The next frame as an OpenCV BGR image.

        """
        small = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if self._prev_hist is not None:
            d = cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
            pix = float(np.abs(gray - self._prev_gray).mean())
            base = statistics.median(self._recent) if self._recent else 0.0
            is_cut = (pix > 25.0 and pix > 4 * max(base, 3.0) and d > 0.04) or d > 2 * self.threshold
            if is_cut and self.n - self.cuts[-1] >= self.min_len:
                self.cuts.append(self.n)
            self._recent.append(pix)
        self._prev_hist, self._prev_gray = hist, gray
        self.n += 1

    def shots(self) -> list[dict]:
        """Shots as ``{"start", "end", "camera": "unset"}`` with inclusive frame bounds.

        Examples:
            >>> det = ShotCutDetector(fps=25)
            >>> det.cuts, det.n = [0, 40], 100
            >>> [(s["start"], s["end"]) for s in det.shots()]
            [(0, 39), (40, 99)]

        """
        if self.n <= 0:
            return []
        out = []
        for i, s in enumerate(self.cuts):
            e = (self.cuts[i + 1] - 1) if i + 1 < len(self.cuts) else self.n - 1
            out.append({"start": s, "end": e, "camera": "unset"})
        return out


def detect_shots(
    video: str | Path,
    threshold: float = DEFAULT_THRESHOLD,
    min_len_s: float = DEFAULT_MIN_LEN_S,
    progress: Callable[[float], None] | None = None,
) -> list[dict]:
    """Decode every frame of ``video`` and return its shots.

    Args:
        video: Path of the video.
        threshold: Passed to :class:`ShotCutDetector`.
        min_len_s: Passed to :class:`ShotCutDetector`.
        progress: Called with the decoded share (below 1 every 250 frames, then 1.0 at the end).

    Returns:
        The shots of :meth:`ShotCutDetector.shots`.

    Raises:
        RuntimeError: The video cannot be opened.

    Examples:
        >>> import tempfile
        >>> red, blue = np.full((54, 96, 3), (0, 0, 255), np.uint8), np.full((54, 96, 3), (255, 0, 0), np.uint8)
        >>> with tempfile.TemporaryDirectory() as d:
        ...     path = Path(d) / "cut.avi"
        ...     writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 54))
        ...     for frame in [red] * 12 + [blue] * 12:
        ...         _ = writer.write(frame)
        ...     writer.release()
        ...     shots = detect_shots(path)
        >>> [(s["start"], s["end"]) for s in shots]
        [(0, 11), (12, 23)]

    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 25.0
    raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total = raw_total if raw_total > 0 else 0
    det = ShotCutDetector(fps, threshold, min_len_s)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            det.update(frame)
            if progress and total and det.n % 250 == 0:
                progress(min(0.99, det.n / total))
    finally:
        cap.release()
    if progress:
        progress(1.0)
    return det.shots()
