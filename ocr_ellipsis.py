"""Conservative OCR ellipsis recovery for preprocessed dialogue images."""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np


_PREFIX = re.compile(r"""^([“‘"']?)([,.]{0,3})(?=[a-zA-Z])""")


@dataclass(frozen=True)
class _Comp:
    x: int
    y: int
    w: int
    h: int
    area: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h


def _has_clear_sky(
    band: np.ndarray, x1: int, x2: int, y_top: int, dot_y: int, cap_h: float
) -> bool:
    ceil_y = max(y_top, dot_y - max(1, int(round(0.06 * cap_h))))
    if ceil_y <= y_top or x2 <= x1:
        return False
    # Mid-height band above a true ellipsis dot must have zero ink (rejects ?, !, :, ;, letters).
    mid_y1 = y_top + int(0.20 * cap_h)
    mid_y2 = min(ceil_y, y_top + int(0.85 * cap_h))
    if mid_y2 > mid_y1 and int(band[mid_y1:mid_y2, x1:x2].sum()) > 0:
        return False
    return float(band[y_top:ceil_y, x1:x2].mean()) <= 0.02


def _is_single_dot(
    c: _Comp, band: np.ndarray, y_top: int, y_base: float, cap_h: float
) -> bool:
    if not (max(2.0, 0.05 * cap_h) <= c.h <= 0.34 * cap_h):
        return False
    if not (max(2.0, 0.05 * cap_h) <= c.w <= 0.42 * cap_h):
        return False
    if not (0.40 <= (c.w / c.h) <= 2.40):
        return False
    if c.area < 0.35 * c.w * c.h:
        return False
    if c.y < y_top + 0.56 * cap_h:
        return False
    if abs(c.bottom - y_base) > max(2.5, 0.22 * cap_h):
        return False
    return _has_clear_sky(band, c.x, c.right, y_top, c.y, cap_h)


def _has_leading_dots(tile: np.ndarray, quoted: bool) -> bool:
    """Search the start of one TSV word, independent of nearby noisy rows."""
    if tile.ndim != 2 or min(tile.shape) < 8:
        return False
    ink = (tile < 128).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    comps = sorted((_Comp(*row) for row in stats.tolist() if row[4] >= 2),
                   key=lambda c: c.x)
    if quoted:
        # Quotes sit high in the box. Ignore just their leading strokes.
        for _ in range(2):
            if comps and comps[0].bottom <= .55 * len(ink):
                comps.pop(0)
    if len(comps) < 4:
        return False
    dots = comps[:3]
    body = [c for c in comps[3:] if c.h >= .4 * len(ink)]
    if not body or dots[-1].right > 2 * len(ink):
        return False
    baseline = float(np.median([c.bottom for c in body]))
    if not all(_is_single_dot(c, ink, 0, baseline, baseline) for c in dots):
        return False
    gap1 = dots[1].x - dots[0].right
    gap2 = dots[2].x - dots[1].right
    return (0 <= min(gap1, gap2) <= max(gap1, gap2) <= .48 * baseline
            and abs(gap1 - gap2) <= max(2, .15 * baseline)
            and max(c.bottom for c in dots) - min(c.bottom for c in dots) <= max(2, .1 * baseline)
            and max(c.w for c in dots) <= 1.8 * min(c.w for c in dots))


def restore_ellipsis(text: str, image: np.ndarray, rows) -> str:
    """Restore only visually confirmed punctuation before an option or quoted word."""
    if image is None or image.ndim != 2:
        return text
    tokens = list(re.finditer(r"\S+", text))
    if [m.group() for m in tokens] != [row["text"] for row in rows]:
        return text
    edits = []
    for token, row in zip(tokens, rows):
        match = _PREFIX.match(token.group())
        if not match or match[2] == "...":
            continue
        if not match[1]:
            start = text.rfind("\n", 0, token.start()) + 1
            if text[start:token.start()].strip() not in ("A", "B", "C", "D"):
                continue
        x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
        if _has_leading_dots(image[y:y+h, x:x+w], bool(match[1])):
            edits.append((token.start() + len(match[1]), token.start() + match.end()))
    for start, end in reversed(edits):
        text = text[:start] + "..." + text[end:]
    return text
