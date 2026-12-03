"""Staff, system and barline detection with OpenCV, for printed music.

1. Staff lines: long horizontal ink runs. The page is cut into vertical
   strips; in each strip, groups of 5 evenly spaced line rows are staff
   pieces. Pieces are linked strip to strip into staves, so slightly curved
   or rotated scans are followed. Up to two staff sizes per page are found
   (a solo staff printed smaller above the piano).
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


def _interlines(strip_peaks: list[list[float]]) -> list[float]:
    """Staff line spacings on the page: the dominant one first, then a second
    one if enough line pairs have it (a score may print the solo instrument's
    staff smaller than the piano's)."""
    diffs = np.concatenate([np.diff(p) for p in strip_peaks if len(p) > 1] or [np.array([])])
    diffs = diffs[(diffs > 4) & (diffs < 80)]
    if diffs.size == 0:
        raise ValueError("no staff lines found")
    out: list[float] = []
    support: list[int] = []
    rest = diffs
    for _ in range(2):
        if rest.size == 0:
            break
        hist = np.bincount(np.round(rest).astype(int))
        mode = int(np.argmax(hist))
        near = rest[np.abs(rest - mode) <= 0.2 * mode]
        if out and len(near) < max(20, 0.1 * support[0]):
            break
        out.append(float(np.median(near)))
        support.append(len(near))
        # drop this spacing and its double (a line missed in a strip)
        rest = rest[(np.abs(rest - mode) > 0.2 * mode) & (np.abs(rest - 2 * mode) > 0.2 * mode)]
    return out


def _interline(strip_peaks: list[list[float]]) -> float:
    return _interlines(strip_peaks)[0]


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
    """Staves of every size on the page; returns them and the dominant interline.

    Faintly printed or scanned staff lines break into dashes and are missed;
    if bridging short gaps finds more staves, that result is used. Otherwise
    the plain one, whose line ends are more exact."""
    try:
        plain = _find_staves(ink)
    except ValueError:
        plain = None
    bridged = _find_staves(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8)))
    if plain is not None and len(plain[0]) >= len(bridged[0]):
        return plain
    return bridged


def _find_staves(ink: np.ndarray) -> tuple[list[Staff], float]:
    H, W = ink.shape
    hmask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(30, W // 40)), np.uint8))
    sw = W // N_STRIPS
    strips = []
    for k in range(N_STRIPS):
        prof = hmask[:, k * sw:(k + 1) * sw].sum(axis=1)
        strips.append(_peaks(prof, 0.5 * sw))
    sizes = _interlines(strips)
    found: list[tuple[Staff, int]] = []
    for n, il in enumerate(sizes):
        for st, strips_hit in _staves_of_size(ink, strips, sw, il):
            # a second size must look like a real staff: across most of the page
            if n > 0 and st.right - st.left < 0.5 * W:
                continue
            found.append((st, strips_hit))
    # where staves of two sizes overlap, keep the one found in more strips
    found.sort(key=lambda f: -f[1])
    staves: list[Staff] = []
    for st, _ in found:
        if all(st.bottom < o.top - 0.5 * o.interline or st.top > o.bottom + 0.5 * o.interline for o in staves):
            staves.append(st)
    staves.sort(key=lambda s: s.top)
    return staves, sizes[0]


def _staves_of_size(ink: np.ndarray, strips: list[list[float]], sw: int, il: float) -> list[tuple[Staff, int]]:
    H, W = ink.shape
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
        # a beam lying on an outer line can make a strip's 5 lines one beam
        # edge short: such a piece has the wrong height, and interpolating
        # through it would put the lines off the ink
        heights = np.array([p[2] - p[1] for p in cl])
        cl = [p for p, h in zip(cl, heights) if abs(h - np.median(heights)) <= 0.3 * il]
        t = _consistent(cl, il)
        if len({p[0] for p in t}) >= 3:
            tracks.append(t)

    # for following lines to their ends: shorter runs, so lines that slope
    # (curved or photographed pages) survive; 4 of 5 lines must agree
    lmask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(9, int(1.5 * il))), np.uint8))
    staves = []
    for t in tracks:
        xs = [p[0] for p in t]
        paths = _line_paths(lmask, t, W)
        left, right = _extent(lmask, paths, il, W)
        step = 2 * il  # beyond the strips the lines may curve: sample densely
        xs_full = sorted(
            {left, right}
            | {x for x in xs if left < x < right}
            | {float(x) for x in np.arange(xs[-1] + step, right, step)}
            | {float(x) for x in np.arange(xs[0] - step, left, -step)}
        )
        lines = [
            [(float(x), float(paths[j, int(round(x))])) for x in xs_full]
            for j in range(5)
        ]
        staves.append((Staff(lines=lines, left=float(left), right=float(right), interline=il), len(t)))
    return staves


def _consistent(cluster, il: float):
    """Keep one piece per strip that continues the staff (dropping e.g. a group
    of 5 picked one line too high because a beam crowds that strip).

    Starting from the piece that best fits the staff's overall line, walk
    strip by strip both ways, accepting the piece closest to where the staff
    is heading if it is within 0.4 interline of it (a bit more across strips
    with no piece). A curved staff drifts gradually and is followed; a wrong piece
    jumps by a whole line and is not."""
    xs = np.array([p[0] for p in cluster])
    cs = np.array([(p[1] + p[2]) / 2 for p in cluster])
    if len(set(xs)) >= 3:
        slopes = [
            (cs[j] - cs[i]) / (xs[j] - xs[i])
            for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]
        ]
        b = float(np.median(slopes)) if slopes else 0.0
        a = float(np.median(cs - b * xs))
        resid = np.abs(cs - (a + b * xs))
    else:  # too few strips for a slope (dropped later as too short)
        b = 0.0
        resid = np.abs(cs - np.median(cs))
    strips = sorted(set(xs))
    step = float(np.min(np.diff(strips))) if len(strips) > 1 else 1.0
    seed = int(np.argmin(resid))
    kept = {xs[seed]: cluster[seed]}
    for direction in (1, -1):
        last_x, last_c, slope = xs[seed], cs[seed], b
        for x in (strips if direction == 1 else strips[::-1]):
            if (x - xs[seed]) * direction <= 0:
                continue
            guess = last_c + slope * (x - last_x)  # where the staff is heading
            idx = [i for i in range(len(cluster)) if xs[i] == x]
            i = min(idx, key=lambda i: abs(cs[i] - guess))
            skipped = abs(x - last_x) / step - 1
            if abs(cs[i] - guess) < (0.4 + 0.15 * skipped) * il:
                kept[x] = cluster[i]
                slope = 0.5 * slope + 0.5 * (cs[i] - last_c) / (x - last_x)
                last_x, last_c = x, cs[i]
    return [kept[x] for x in sorted(kept)]


def _line_paths(hmask: np.ndarray, track, W: int) -> np.ndarray:
    """y of each of the 5 lines at every column (5 x W). Between the strips
    where the staff was found, interpolated; beyond them, traced along the
    ink, so a staff that curves near the page edge is followed to its end."""
    xs = np.array([p[0] for p in track], float)
    tops = np.array([p[1] for p in track], float)
    bots = np.array([p[2] for p in track], float)
    cols = np.arange(W)
    t, b = np.interp(cols, xs, tops), np.interp(cols, xs, bots)
    ys = np.array([t + (b - t) * j / 4 for j in range(5)])
    H = hmask.shape[0]

    gaps = np.diff(ys[:, int(xs[-1])])
    reach = max(2, int(0.15 * float(np.median(gaps)))) if gaps.size else 2

    def trace(start: int, stop: int, step: int) -> None:
        y = ys[:, start].copy()
        for x in range(start, stop, step):
            shifts = np.full(5, np.nan)
            for j in range(5):
                yi = int(round(y[j]))
                lo, hi = max(0, yi - reach), min(H, yi + reach + 1)
                hits = np.flatnonzero(hmask[lo:hi, x])
                if hits.size:
                    shifts[j] = lo + hits[np.argmin(np.abs(lo + hits - y[j]))] - y[j]
            found = ~np.isnan(shifts)
            if found.sum() >= 3:
                # each line follows its own ink (a photographed page can make
                # the staff wider towards one side); a missing line moves
                # with the others
                shifts[~found] = np.median(shifts[found])
                y += 0.5 * shifts
            ys[:, x] = y

    trace(int(xs[-1]), W, 1)
    trace(int(xs[0]), -1, -1)
    return ys


def _extent(hmask: np.ndarray, paths: np.ndarray, il: float, W: int) -> tuple[float, float]:
    """Left/right end of a staff: columns where at least 4 of the 5 lines have ink."""
    cols = np.arange(W)
    H = hmask.shape[0]
    count = np.zeros(W, int)
    for j in range(5):
        ys = np.round(paths[j]).astype(int)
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
        return 0.0, float(W - 1)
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

def _ink_runs(occupied: np.ndarray, min_gap: int) -> list[tuple[int, int]]:
    """Column runs of ink [a, b), joining runs separated by fewer than min_gap columns."""
    runs: list[list[int]] = []
    for x in np.flatnonzero(occupied):
        if runs and x - runs[-1][1] < min_gap:
            runs[-1][1] = x + 1
        else:
            runs.append([x, x + 1])
    return [tuple(r) for r in runs]


def header_stops(gray: np.ndarray, page: Page) -> None:
    """Estimate where each line-start header (clef and key signature) ends.

    The header is the clef, then the glyphs right after it that look like
    accidentals: each has a short upright stroke (1.5 to 4.2 interlines) and
    no notehead. A rest, a time signature or a note ends it: a rest and the
    digits have no such stroke, a note has a head and a longer stem. (A time
    signature is left with the music: it belongs to its bar.)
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
            # key signatures reach ~1.5 interlines above the staff, ~1 below
            yt, yb = max(0, int(st.top - 1.5 * il)), int(st.bottom + 1.0 * il)
            band = nolines[yt:yb, x0:limit].copy()
            if band.size == 0:
                st.header_stop = float(st.left + 2.5 * il)
                continue
            # ignore specks (scan dust, dots)
            n, lab, stats, _ = cv2.connectedComponentsWithStats(band)
            small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0.1 * il * il)
            band[np.isin(lab, small[small > 0])] = 0
            hcols = heads[yt:yb, x0:limit].any(axis=0)
            # upright strokes of accidental length (not stems, not barlines),
            # on the raw ink: removing staff lines cuts strokes at every line
            # (taller than the band: a high sharp reaches ~2.5 interlines up)
            raw = ink[max(0, int(st.top - 3 * il)):int(st.bottom + 1.5 * il), x0:limit]
            up = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((max(3, int(1.5 * il)), 1), np.uint8))
            longer = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((max(4, int(4.2 * il)), 1), np.uint8))
            acc_cols = (up & (1 - cv2.dilate(longer, np.ones((1, 3), np.uint8)))).any(axis=0)

            runs = _ink_runs(band.any(axis=0), max(1, int(0.15 * il)))
            if not runs:
                st.header_stop = float(st.left + 2.5 * il)
                continue
            # the clef: the first run(s), at least 2 interlines wide together
            k, end = 0, runs[0][1]
            while end < 2.0 * il and k + 1 < len(runs):
                k += 1
                end = runs[k][1]
            nxt = None
            for a, b in runs[k + 1:]:
                if a - end > 1.5 * il or hcols[a:b].any() or not acc_cols[a:b].any():
                    nxt = a
                    break
                end = b
            stop = end + (0.3 * il if nxt is None else min(0.3 * il, (nxt - end) / 2))
            # never past a notehead (a tie or slur can join the first note to
            # the clef and key into one block); a clef's bulb looks like a
            # head, so only heads beyond the clef's ~3 interlines count
            later = np.flatnonzero(hcols)
            later = later[later >= 3.0 * il]
            if later.size:
                stop = min(stop, later[0] - 0.6 * il)
            st.header_stop = float(max(st.left + 2.5 * il, x0 + stop))


def smooth_header_stops(pages: list[Page], window: int = 5, tolerance: float = 1.2) -> None:
    """Make header widths consistent along each staff's lines.

    Clef and key signature rarely change from line to line, so a width far
    from the median of the surrounding lines (a time signature, rest or note
    taken in, or a key signature cut through) is replaced by that median. A
    real key change at a movement start survives: the following lines agree
    with it."""
    counts = [len(s.staves) for p in pages for s in p.systems]
    if not counts:
        return
    for k in range(max(counts)):
        seq = [s.staves[k] for p in pages for s in p.systems if k < len(s.staves)]
        widths = [(st.header_stop - st.left) / st.interline if st.header_stop else None for st in seq]
        for i, st in enumerate(seq):
            if widths[i] is None:
                continue
            near = [w for w in widths[max(0, i - window):i] + widths[i + 1:i + 1 + window] if w is not None]
            if len(near) < 3:
                continue
            med = float(np.median(near))
            if abs(widths[i] - med) > tolerance:
                st.header_stop = float(st.left + med * st.interline)

