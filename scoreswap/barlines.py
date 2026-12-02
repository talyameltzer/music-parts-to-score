"""Turn barline *candidates* into real barlines, and staves into systems.

Early layout detection (Audiveris's GRID step, or any simple detector) reports
every vertical stroke spanning a staff as a possible barline, which includes
many note stems. Two tests separate them:

- In a multi-staff system, a barline appears at the same x on (almost) every
  staff; a stem belongs to one staff only.
- On a single staff (a part), a barline stops at the outer staff lines and has
  no notehead attached; a stem either continues beyond the staff or has a
  notehead at one end.

Staves are also regrouped into systems of a fixed size, because detectors
sometimes split a system whose barlines are broken between staves.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from .layout import Page, Staff, System


# ------------------------------------------------------------ systems

def common_staff_count(pages: list[Page]) -> int:
    """Staves per system as the most common value (weighted by staves)."""
    c = Counter()
    for p in pages:
        for s in p.systems:
            c[len(s.staves)] += len(s.staves)
    return c.most_common(1)[0][0] if c else 1


def regroup_systems(pages: list[Page], n: int) -> tuple[list[Page], list[str]]:
    """Regroup each page's staves, top to bottom, into systems of n staves.
    Returns the pages and warnings for pages whose staff count isn't a multiple of n."""
    warnings = []
    out = []
    for p in pages:
        staves = sorted((st for s in p.systems for st in s.staves), key=lambda st: st.top)
        if len(staves) % n:
            warnings.append(
                f"page {p.number}: {len(staves)} staves is not a multiple of {n}; "
                "the last system on the page is incomplete"
            )
        systems = [System(staves[i:i + n]) for i in range(0, len(staves), n)]
        out.append(Page(p.number, systems))
    return out, warnings


# ------------------------------------------------------------ multi-staff test

def _stem_end_head(ink: np.ndarray, heads: np.ndarray, staves: list[Staff], k: int,
                   x0: float, x1: float) -> bool:
    """Is the stroke at [x0, x1] on staff k a stem? Follow it beyond the staff
    both ways; a stem ends at a notehead before reaching the next staff, a
    barline either stops at the staff or runs on into the next staff."""
    st = staves[k]
    il = st.interline
    H, W = ink.shape
    xc = (x0 + x1) / 2
    xa, xb = max(0, int(x0) - 1), min(W, int(x1) + 2)
    lim_up = staves[k - 1].y_bottom(xc) if k > 0 else st.y_top(xc) - 6 * il
    lim_dn = staves[k + 1].y_top(xc) if k + 1 < len(staves) else st.y_bottom(xc) + 6 * il
    w = int(1.1 * il)
    for y, step, lim in ((int(st.y_top(xc)), -1, lim_up), (int(st.y_bottom(xc)), 1, lim_dn)):
        while 0 < y < H - 1 and ink[y + step, xa:xb].any() and abs(y - lim) > 0.5 * il:
            y += step
        if abs(y - lim) <= 0.5 * il:
            continue  # runs into the neighbouring staff: a system barline
        box = heads[max(0, int(y - il)):min(H, int(y + il)), max(0, xa - w):min(W, xb + w)]
        if box.size and box.any():
            return True
    return False


def filter_by_system(pages: list[Page], images: dict[int, np.ndarray] | None = None) -> list[Page]:
    """Keep barlines that line up on most staves of their system, and give
    every staff of the system the same set. With the page images, also drop
    clusters that are stems on two or more staves: notes played together
    have stems at the same x on every staff."""
    out = []
    for p in pages:
        if not p.systems:  # title page, blank page
            out.append(p)
            continue
        ink = None
        heads_by_size: dict[int, np.ndarray] = {}
        if images is not None:
            ink = _ink(images[p.number])

        def heads_for(st: Staff) -> np.ndarray:
            key = int(round(st.interline))  # staves may differ in size
            if key not in heads_by_size:
                heads_by_size[key] = _noteheads(ink, st.interline)
            return heads_by_size[key]

        systems = []
        for s in p.systems:
            n = len(s.staves)
            if n == 1:
                systems.append(s)
                continue
            # one staff may miss a barline (a break in the scan) only in larger
            # systems: with 3 staves, the two piano staves alone would let
            # every chord played by both hands pass
            need = n if n <= 3 else n - 1
            il = s.staves[0].interline
            cands = sorted(
                (x0, x1, k) for k, st in enumerate(s.staves) for x0, x1 in st.barlines
            )
            kept: list[tuple[float, float]] = []
            i = 0
            while i < len(cands):
                # cluster candidates within half an interline of each other
                j = i
                while j + 1 < len(cands) and cands[j + 1][0] - cands[i][0] < 0.5 * il:
                    j += 1
                cluster = cands[i : j + 1]
                if len({k for _, _, k in cluster}) >= need:
                    x0 = min(c[0] for c in cluster)
                    x1 = max(c[1] for c in cluster)
                    stems = 0 if ink is None else sum(
                        _stem_end_head(ink, heads_for(s.staves[k]), s.staves, k, x0, x1) for k in range(n)
                    )
                    if stems < 2:
                        kept.append((x0, x1))
                i = j + 1
            systems.append(System([replace(st, barlines=list(kept)) for st in s.staves]))
        out.append(Page(p.number, systems))
    return out


# ------------------------------------------------------------ single-staff test

def _ink(gray: np.ndarray) -> np.ndarray:
    return (gray < 128).astype(np.uint8)


def _without_staff_lines(ink: np.ndarray, interline: float) -> np.ndarray:
    k = max(15, int(3 * interline))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    return ink & (1 - lines)


def _noteheads(ink: np.ndarray, interline: float, need_stem: bool = False) -> np.ndarray:
    """Mask of solid noteheads.

    An opening with a disc a bit smaller than a notehead, on the raw ink (so
    heads on staff lines stay whole), removes stems, staff lines, thin beams,
    dots and most text. What survives is then kept only if it is notehead-
    shaped: thick beams, clefs, time signatures and bold letters survive the
    opening but are too long, too tall or too small; rests have no stem.
    """
    k = max(5, int(0.7 * interline)) | 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, disc)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    il = interline
    # stems: vertical strokes at least 2 interlines long
    stems = (cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(5, int(2.0 * il)), 1), np.uint8))
             if need_stem else None)
    side = max(2, int(0.2 * il))
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        keep[i] = (
            0.35 * il * il <= area <= 2.0 * il * il
            and w <= 1.9 * il
            and 0.9 * il <= h <= 1.5 * il  # rests, beam ends, fermatas are flatter; a ledger line can add a bit
            and area / float(w * h) < 0.88  # an ellipse fills ~0.8 of its box, a rest block ~1
            # a whole/half rest can look just like a head, but it is wider
            # than tall and has no stem. Off for barline filtering, where a
            # missed head would let a stem pass as a barline
            and (not need_stem or w < 1.25 * h
                 or stems[y:y + h, max(0, x - side):x + w + side].any())
        )
    return keep[labels].astype(np.uint8)


def is_barline(
    ink: np.ndarray, nolines: np.ndarray, heads: np.ndarray, st: Staff, x0: float, x1: float,
) -> bool:
    il = st.interline
    H, W = ink.shape
    xc = (x0 + x1) / 2
    yt, yb = st.y_top(xc), st.y_bottom(xc)
    xa, xb = max(0, int(x0) - 1), min(W, int(x1) + 2)

    # 1. a continuous vertical stroke over the whole staff height
    col = ink[int(yt):int(yb) + 1, xa:xb]
    if col.size == 0 or col.mean(axis=0).max() < 0.85:
        return False

    # 2. it must not continue beyond the staff (stems often do)
    def coverage(y0: float, y1: float) -> float:
        band = nolines[max(0, int(y0)):min(H, int(y1)), xa:xb]
        return float(band.mean(axis=0).max()) if band.size else 0.0

    if coverage(yt - 1.2 * il, yt - 0.25 * il) > 0.6 or coverage(yb + 0.25 * il, yb + 1.2 * il) > 0.6:
        return False

    # 3. no notehead at either end of the stroke (a stem's head sits right beside it)
    w = int(1.1 * il)
    for ya, yz in ((yt - 1.0 * il, yt + 1.0 * il), (yb - 1.0 * il, yb + 1.0 * il)):
        box = heads[max(0, int(ya)):min(H, int(yz)), max(0, xa - w):min(W, xb + w)]
        if box.size and box.any():
            return False
    return True


def filter_by_image(pages: list[Page], images: dict[int, np.ndarray]) -> list[Page]:
    """Single-staff pages: keep candidates that look like barlines in the image."""
    out = []
    for p in pages:
        img = images[p.number]
        ink = _ink(img)
        nolines = heads = None
        systems = []
        for s in p.systems:
            staves = []
            for st in s.staves:
                if nolines is None:
                    nolines = _without_staff_lines(ink, st.interline)
                    heads = _noteheads(ink, st.interline)
                keep = [(a, b) for a, b in st.barlines if is_barline(ink, nolines, heads, st, a, b)]
                staves.append(replace(st, barlines=keep))
            systems.append(System(staves))
        out.append(Page(p.number, systems))
    return out
