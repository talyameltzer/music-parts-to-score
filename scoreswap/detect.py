"""Staff, system and barline detection with OpenCV, for printed music.

1. Staff lines: long horizontal ink runs. The page is cut into vertical
   strips; in each strip, groups of 5 evenly spaced line rows are staff
   pieces. Pieces are linked strip to strip into staves, so slightly curved
   or rotated scans are followed.
2. Systems: consecutive staves joined by a vertical stroke across the gap
   between them (system line at the left, or barlines) belong together.
3. Barline candidates: thin vertical strokes covering a staff from its top to
   its bottom line. These include stems; `barlines.py` sorts them out.
4. Header: where the line-start clef / key / time signature area ends.
"""

from __future__ import annotations

import cv2
import numpy as np

from .layout import Page, Staff, System

N_STRIPS = 24


def _binarize(gray: np.ndarray) -> np.ndarray:
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink.astype(np.uint8)


def _peaks(profile: np.ndarray, threshold: float) -> list[float]:
    """Centres of runs of rows whose value is above threshold."""
    rows = np.flatnonzero(profile > threshold)
    if rows.size == 0:
        return []
    splits = np.flatnonzero(np.diff(rows) > 1) + 1
    return [float(g.mean()) for g in np.split(rows, splits)]


def _interline(strip_peaks: list[list[float]]) -> float:
    diffs = np.concatenate([np.diff(p) for p in strip_peaks if len(p) > 1] or [np.array([])])
    diffs = diffs[(diffs > 4) & (diffs < 80)]
    if diffs.size == 0:
        raise ValueError("no staff lines found")
    hist = np.bincount(np.round(diffs).astype(int))
    mode = int(np.argmax(hist))
    near = diffs[np.abs(diffs - mode) <= 0.2 * mode]
    return float(np.median(near))


def _staff_pieces(peaks: list[float], il: float) -> list[tuple[float, float]]:
    """(top, bottom) of each run of 5 evenly spaced lines."""
    out, i = [], 0
    while i + 4 < len(peaks):
        d = np.diff(peaks[i:i + 5])
        if np.all((d > 0.75 * il) & (d < 1.3 * il)):
            out.append((peaks[i], peaks[i + 4]))
            i += 5
        else:
            i += 1
    return out


def find_staves(ink: np.ndarray) -> tuple[list[Staff], float]:
    H, W = ink.shape
    hmask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(30, W // 40)), np.uint8))
    sw = W // N_STRIPS
    strips = []
    for k in range(N_STRIPS):
        prof = hmask[:, k * sw:(k + 1) * sw].sum(axis=1)
        strips.append(_peaks(prof, 0.5 * sw))
    il = _interline(strips)

    # Group pieces into staves by their height on the page. Staves are always
    # several interlines apart, while a (deskewed) staff drifts by far less.
    pieces = [
        ((k + 0.5) * sw, top, bottom)
        for k, peaks in enumerate(strips)
        for top, bottom in _staff_pieces(peaks, il)
    ]
    pieces.sort(key=lambda p: (p[1] + p[2]) / 2)
    clusters: list[list[tuple[float, float, float]]] = []
    for p in pieces:
        c = (p[1] + p[2]) / 2
        if clusters and c - (clusters[-1][-1][1] + clusters[-1][-1][2]) / 2 < 2.0 * il:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    tracks = []
    for cl in clusters:
        t = _consistent(cl, il)
        if len({p[0] for p in t}) >= 3:
            tracks.append(t)

    staves = []
    for t in tracks:
        xs = [p[0] for p in t]
        left, right = _extent(hmask, t, il, W)
        xs_full = [left] + [x for x in xs if left < x < right] + [right]
        tops = np.interp(xs_full, xs, [p[1] for p in t])
        bots = np.interp(xs_full, xs, [p[2] for p in t])
        lines = [
            [(float(x), float(tp + (bt - tp) * j / 4)) for x, tp, bt in zip(xs_full, tops, bots)]
            for j in range(5)
        ]
        staves.append(Staff(lines=lines, left=float(left), right=float(right), interline=il))
    staves.sort(key=lambda s: s.top)
    return staves, il


def _consistent(cluster, il: float):
    """Drop pieces that don't fit the staff's overall line (e.g. a group of 5
    picked one line too high because notes crowd that strip); keep one piece
    per strip."""
    xs = np.array([p[0] for p in cluster])
    cs = np.array([(p[1] + p[2]) / 2 for p in cluster])
    if len(set(xs)) >= 3:
        # robust straight-line fit of centre vs x (Theil-Sen style median slope)
        slopes = [
            (cs[j] - cs[i]) / (xs[j] - xs[i])
            for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]
        ]
        b = float(np.median(slopes)) if slopes else 0.0
        a = float(np.median(cs - b * xs))
        resid = np.abs(cs - (a + b * xs))
    else:
        resid = np.abs(cs - np.median(cs))
    by_x: dict[float, tuple[float, tuple]] = {}
    for p, r in zip(cluster, resid):
        if r < 0.5 * il and (p[0] not in by_x or r < by_x[p[0]][0]):
            by_x[p[0]] = (r, p)
    return [by_x[x][1] for x in sorted(by_x)]


def _extent(hmask: np.ndarray, track, il: float, W: int) -> tuple[float, float]:
    """Left/right end of a staff: columns where at least 4 of the 5 lines have ink."""
    xs = [p[0] for p in track]
    cols = np.arange(W)
    tops = np.interp(cols, xs, [p[1] for p in track])
    bots = np.interp(cols, xs, [p[2] for p in track])
    H = hmask.shape[0]
    count = np.zeros(W, int)
    for j in range(5):
        ys = np.round(tops + (bots - tops) * j / 4).astype(int)
        hit = np.zeros(W, bool)
        for dy in (-2, -1, 0, 1, 2):
            yy = np.clip(ys + dy, 0, H - 1)
            hit |= hmask[yy, cols] > 0
        count += hit
    good = count >= 4
    # longest run, bridging gaps up to 2 interlines (text or notes over the lines)
    gap = int(2 * il)
    runs, start, last = [], None, None
    for x in np.flatnonzero(good):
        if start is None:
            start = last = x
        elif x - last > gap:
            runs.append((start, last))
            start = last = x
        else:
            last = x
    if start is not None:
        runs.append((start, last))
    if not runs:
        return float(xs[0]), float(xs[-1])
    a, b = max(runs, key=lambda r: r[1] - r[0])
    return float(a), float(b)


def _joined(ink: np.ndarray, upper: Staff, lower: Staff) -> bool:
    """Is there a vertical stroke crossing the whole gap between two staves?"""
    x0, x1 = int(max(upper.left, lower.left)), int(min(upper.right, lower.right))
    H = ink.shape[0]
    found = 0
    for x in range(max(0, x0 - 3), x1):
        y1, y2 = int(upper.y_bottom(x)) + 2, int(lower.y_top(x)) - 1
        if y2 - y1 < 3:
            continue
        col = ink[y1:min(H, y2), max(0, x - 1):x + 2].max(axis=1)
        if col.mean() > 0.95:
            found += 1
            if x < x0 + 2 * upper.interline or found >= 6:  # system line, or a few barline columns
                return True
    return False


def group_systems(ink: np.ndarray, staves: list[Staff]) -> list[System]:
    systems: list[list[Staff]] = []
    for st in staves:
        if systems and _joined(ink, systems[-1][-1], st):
            systems[-1].append(st)
        else:
            systems.append([st])
    return [System(s) for s in systems]


def barline_candidates(ink: np.ndarray, st: Staff) -> list[tuple[float, float]]:
    """Thin strokes covering the staff from top to bottom line."""
    il = st.interline
    H = ink.shape[0]
    x0, x1 = int(st.left), int(st.right) + 1
    frac = np.zeros(x1 - x0)
    for i, x in enumerate(range(x0, x1)):
        yt, yb = int(round(st.y_top(x))), int(round(st.y_bottom(x)))
        col = ink[max(0, yt):min(H, yb + 1), x]
        frac[i] = col.mean() if col.size else 0
    cols = np.flatnonzero(frac >= 0.9) + x0
    out = []
    if cols.size:
        splits = np.flatnonzero(np.diff(cols) > 1) + 1
        for g in np.split(cols, splits):
            if g[-1] - g[0] + 1 <= 1.2 * il:  # wider is a solid shape, not a line
                out.append((float(g[0]), float(g[-1] + 1)))
    return out


def detect_page(gray: np.ndarray, number: int) -> Page:
    ink = _binarize(gray)
    try:
        staves, _ = find_staves(ink)
    except ValueError:
        return Page(number, [])
    for st in staves:
        st.barlines = barline_candidates(ink, st)
    return Page(number, group_systems(ink, staves))


# ------------------------------------------------------------ header

def header_stops(gray: np.ndarray, page: Page) -> None:
    """Estimate where each line-start header (clef, key, time) ends.

    The header is a few glyphs separated by small gaps. It ends before the
    first notehead, and at the first clear horizontal gap after the clef.
    """
    from .barlines import _noteheads, _without_staff_lines

    ink = _binarize(gray)
    for s in page.systems:
        for st in s.staves:
            il = st.interline
            nolines = _without_staff_lines(ink, il)
            heads = _noteheads(ink, il)
            x0 = int(st.left)
            first_bar = min([b[0] for b in st.barlines if b[0] > st.left + 3 * il] or [st.right])
            limit = int(min(first_bar, st.left + 14 * il))
            yt, yb = int(st.top - 2 * il), int(st.bottom + 2 * il)
            band = nolines[max(0, yt):yb, x0:limit]
            hband = heads[int(st.top - 1.5 * il):int(st.bottom + 1.5 * il), x0:limit]
            head_cols = np.flatnonzero(hband.any(axis=0))
            stop = limit
            if head_cols.size:
                stop = min(stop, x0 + int(head_cols[0] - 0.8 * il))
            # first gap >= 1 interline after the clef (clef is ~3 interlines wide)
            occupied = band.any(axis=0)
            start = int(3.0 * il)
            run = 0
            for i in range(start, len(occupied)):
                run = run + 1 if not occupied[i] else 0
                if run >= il:
                    stop = min(stop, x0 + i - run + 1 + int(0.3 * il))
                    break
            st.header_stop = float(max(st.left + 2.5 * il, stop))
