"""Contact sheets: many small images with captions on one picture, so one image read covers ~20 items."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Letterbox ``img`` into a w x h tile.

    Args:
        img: BGR image.
        w: Tile width.
        h: Tile height.

    Returns:
        A black ``(h, w, 3)`` tile with ``img`` scaled to fit and centred.

    Examples:
        >>> tile = fit(np.full((100, 100, 3), 255, np.uint8), 40, 20)
        >>> tile.shape, int(tile[:, :10].max()), int(tile[:, 10:30].min())
        ((20, 40, 3), 0, 255)

    """
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), cv2.INTER_AREA)
    tile = np.zeros((h, w, 3), np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    tile[y : y + r.shape[0], x : x + r.shape[1]] = r
    return tile


def contact_sheet(
    items: Sequence[tuple[np.ndarray, str]],
    cols: int,
    tile_wh: tuple[int, int] = (320, 180),
    caption_h: int = 22,
) -> np.ndarray:
    """Grid of (image, caption) tiles, captions drawn above each tile.

    Args:
        items: Images with their captions, filled row by row.
        cols: Tiles per row.
        tile_wh: Tile width and height; images are letterboxed into it.
        caption_h: Height of the caption band above each tile.

    Returns:
        The sheet as a BGR image on a dark grey background.

    Examples:
        >>> img = np.zeros((90, 160, 3), np.uint8)
        >>> contact_sheet([(img, "a"), (img, "b"), (img, "c")], cols=2).shape
        (404, 640, 3)

    """
    w, h = tile_wh
    rows = max(1, -(-len(items) // cols))
    sheet = np.full((rows * (h + caption_h), cols * w, 3), 32, np.uint8)
    for i, (img, cap) in enumerate(items):
        r, c = divmod(i, cols)
        y, x = r * (h + caption_h), c * w
        sheet[y + caption_h : y + caption_h + h, x : x + w] = fit(img, w, h)
        cv2.putText(sheet, cap, (x + 4, y + caption_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return sheet
