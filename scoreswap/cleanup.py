"""Page clean-up after composing.

- erase_label: the instrument name left of the replaced staff. Scores often
  print a second line like "(écrit en ut)" / "in C" that is wrong once the
  written part is pasted in; mode "first-line" keeps only the name.
- remove_stamps: marks that repeat at the same place in a page corner on most
  pages, such as a scanning app's watermark. Page numbers differ from page to
  page and centred plate numbers are outside the corners, so both stay.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .document import Document

INK = 160  # grey level below which a pixel is ink


def _text_lines(ink: np.ndarray, il: float) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) of the text lines in a binary region."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        # letters: not specks, not brackets/braces (taller than ~3 staff spaces)
        keep[i] = a >= 0.05 * il * il and h <= 3.5 * il and w <= 12 * il
    glyphs = keep[lab].astype(np.uint8)
    if not glyphs.any():
        return []
    # join letters into words and lines
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(1.5 * il) | 1, 1))
    joined = cv2.dilate(glyphs, k)
    rows = joined.any(axis=1)
    lines, y = [], 0
    while y < len(rows):
        if rows[y]:
            y0 = y
            while y < len(rows) and rows[y]:
                y += 1
            if y - y0 >= 0.4 * il:
                cols = np.flatnonzero(glyphs[y0:y].any(axis=0))
                lines.append((int(cols[0]), y0, int(cols[-1]) + 1, y))
        y += 1
    # an accent or dot just above a line belongs to it
    merged: list[list[int]] = []
    for ln in lines:
        if merged and ln[1] - merged[-1][3] < 0.25 * il:
            m = merged[-1]
            merged[-1] = [min(m[0], ln[0]), m[1], max(m[2], ln[2]), ln[3]]
        else:
            merged.append(list(ln))
    return [tuple(m) for m in merged]


def erase_label(pages: dict[int, np.ndarray], score: Document, staff: int, mode: str) -> int:
    """Erase the label of `staff` on every system. Returns lines erased."""
    if mode == "keep":
        return 0
    erased = 0
    for p in score.pages:
        img = pages[p.number]
        for sy in p.systems:
            if staff >= len(sy.staves):  # incomplete system
                continue
            st = sy.staves[staff]
            il = st.interline
            x = st.left
            above = sy.staves[staff - 1].y_bottom(x) if staff > 0 else st.y_top(x) - 6 * il
            below = sy.staves[staff + 1].y_top(x) if staff + 1 < len(sy.staves) else st.y_bottom(x) + 6 * il
            y0 = int(max(0, (above + st.y_top(x)) / 2))
            y1 = int(min(img.shape[0], (st.y_bottom(x) + below) / 2))
            x1 = int(x - 1.0 * il)  # stay clear of the system bracket
            if x1 <= 0 or y1 <= y0:
                continue
            region = img[y0:y1, :x1]
            ink = (region < INK).astype(np.uint8)
            lines = _text_lines(ink, il)
            drop = lines if mode == "erase" else lines[1:]
            for lx0, ly0, lx1, ly1 in drop:
                pad = int(0.2 * il)
                region[max(0, ly0 - pad):ly1 + pad, max(0, lx0 - pad):lx1 + pad] = 255
                erased += 1
    return erased


@dataclass
class Stamp:
    corner: str
    pages: list[int]


def _corners(img: np.ndarray, fh: float = 0.10, fw: float = 0.40):
    H, W = img.shape
    h, w = int(fh * H), int(fw * W)
    return {
        "top left": (0, 0, w, h), "top right": (W - w, 0, W, h),
        "bottom left": (0, H - h, w, H), "bottom right": (W - w, H - h, W, H),
    }


def _protected(score: Document, n: int) -> list[tuple[float, float]]:
    """Vertical spans of the page's systems, which a stamp may not touch."""
    out = []
    for sy in score.page(n).systems:
        il = sy.staves[0].interline
        out.append((sy.staves[0].top - 3 * il, sy.staves[-1].bottom + 3 * il))
    return out


def remove_stamps(pages: dict[int, np.ndarray], score: Document, min_share: float = 0.6,
                  min_match: float = 0.75) -> list[Stamp]:
    nums = sorted(pages)
    if len(nums) < 3:
        return []
    need = max(3, int(np.ceil(min_share * len(nums))))
    found: list[Stamp] = []
    for corner in ("top left", "top right", "bottom left", "bottom right"):
        done: set[tuple[int, int]] = set()
        for ref in nums[: len(nums) - need + 1]:
            img = pages[ref]
            W = img.shape[1]
            cx0, cy0, cx1, cy1 = _corners(img)[corner]
            ink = (img[cy0:cy1, cx0:cx1] < INK).astype(np.uint8)
            blobs = cv2.dilate(ink, np.ones((int(0.012 * W) | 1,) * 2, np.uint8))
            n, _, stats, _ = cv2.connectedComponentsWithStats(blobs)
            for i in range(1, n):
                x, y, w, h, _ = stats[i]
                if w < 0.02 * W or h < 0.015 * W:  # page numbers and specks
                    continue
                key = (round((cx0 + x) / (0.02 * W)), round((cy0 + y) / (0.02 * W)))
                if key in done:
                    continue
                tpl = img[cy0 + y:cy0 + y + h, cx0 + x:cx0 + x + w]
                hits = {}
                for m in nums:
                    other = pages[m]
                    ox0, oy0, ox1, oy1 = _corners(other)[corner]
                    area = other[oy0:oy1, ox0:ox1]
                    if area.shape[0] < h or area.shape[1] < w:
                        continue
                    res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
                    _, best, _, (bx, by) = cv2.minMaxLoc(res)
                    # same place, measured from the page corner
                    same = (abs((bx + ox0) - (x + cx0) - (other.shape[1] - W)) < 0.03 * W
                            if "right" in corner else abs(bx - x) < 0.03 * W)
                    if best >= min_match and same:
                        hits[m] = (ox0 + bx, oy0 + by)
                if len(hits) < need:
                    continue
                done.add(key)
                erased = []
                for m, (hx, hy) in hits.items():
                    if any(a < hy + h and hy < b for a, b in _protected(score, m)):
                        continue  # overlaps music: never erase
                    pad = int(0.004 * W)
                    pages[m][max(0, hy - pad):hy + h + pad, max(0, hx - pad):hx + w + pad] = 255
                    erased.append(m)
                if erased:
                    found.append(Stamp(corner, sorted(erased)))
    return found
