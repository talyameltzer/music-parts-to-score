"""Pair the bars of a part with the bars of one score staff.

Two fingerprints per bar, both unaffected by transposition (which moves notes
up or down, not sideways):

- noteheads: the number of solid noteheads (cheap);
- ink profile: how much ink each column of the staff holds, staff lines
  removed (stems, beams, rests, hollow heads all count). Profiles are compared
  with dynamic time warping, because a score spaces notes differently from a
  part (it must fit all its instruments).

The two bar sequences are aligned by dynamic programming with these steps:
  1:1   a part bar matches a score bar
  2:1   two part bars make one score bar (a stem mistaken for a barline in the part)
  1:2   one part bar spans two score bars (the reverse, or a missed part barline)
  rest  a multi-bar rest in the part covers k empty bars in the score
  skip  a bar on either side matches nothing (penalised; shown for review)

A fast pass with notehead counts runs against every score staff and picks the
part's staff (the one that aligns best); a second pass with the ink profiles
refines the alignment in a band around the first pass's path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np

from .barlines import _ink, _noteheads, _without_staff_lines
from .document import Document
from .layout import Bar

SKIP = 1.2  # cost of leaving a bar unmatched
MERGE = 0.5  # extra cost of a 2:1 or 1:2 step
REST_BAR = 0.05  # cost per empty score bar covered by a multi-bar rest
HEAD_REACH = 5.0  # interlines above/below the staff where noteheads are counted
PROFILE_REACH = 2.5  # same, for the ink profile
NOT_EMPTY = 2.0  # cost per non-empty score bar under a multi-bar rest
PLAIN_REST = 0.1  # extra per bar when the part bar isn't recognised as a multi-bar rest
MAX_REST = 60
PROFILE_WEIGHT = 8.0  # DTW profile distances are ~0.05 (match) to ~0.15 (no match)
BAND = 12  # refinement pass: how far (in bars) from the first path to search
DOUBTFUL = 1.0  # matches costing more than this are flagged for review


@dataclass(frozen=True)
class Fingerprint:
    count: int  # solid noteheads
    profile: tuple[float, ...]  # ink per half-interline column slice, in interlines
    multirest: bool = False  # a multi-bar rest (thick bar across the staff middle)

    @property
    def empty(self) -> bool:
        return self.count == 0 or self.multirest


def _line_thickness(ink: np.ndarray, st, xa: int, xb: int) -> float:
    """Median vertical run of ink through the staff lines, sampled across [xa, xb)."""
    runs = []
    H = ink.shape[0]
    for x in np.linspace(xa, xb - 1, 15).astype(int):
        for j in range(5):
            y = int(round(np.interp(x, [p[0] for p in st.lines[j]], [p[1] for p in st.lines[j]])))
            if not (0 <= y < H) or not ink[y, x]:
                continue
            a = b = y
            while a > 0 and ink[a - 1, x] and y - a < 10:
                a -= 1
            while b < H - 1 and ink[b + 1, x] and b - y < 10:
                b += 1
            runs.append(b - a + 1)
    return float(np.median(runs)) if runs else 2.0


def _has_multirest(ink: np.ndarray, st, xa: int, xb: int) -> bool:
    """A multi-bar rest is a thick horizontal bar, at least 2.5 interlines
    long, between the 2nd and 4th staff lines (on the raw ink: removing staff
    lines would remove it too). The kernel is taller than a staff line."""
    il = st.interline
    xm = (xa + xb) / 2
    ya, yb = int(st.y_top(xm) + 1.0 * il), int(st.y_bottom(xm) + 0.3 * il)
    band = ink[ya:yb, xa:xb]
    if band.size == 0:
        return False
    # clearly thicker than this staff's lines (some scans have heavy lines)
    thick = max(int(0.45 * il), int(1.8 * _line_thickness(ink, st, xa, xb)) + 1)
    kernel = np.ones((max(3, thick), max(5, int(2.5 * il))), np.uint8)
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
    # level (a beam is usually slanted), with end strokes (a staff line
    # thickened by a tie has none). Engravers put it on the middle line or lower.
    n, _, stats, cents = cv2.connectedComponentsWithStats(opened)
    H = ink.shape[0]

    def end_stroke(x: int, yc: int) -> bool:
        # a vertical stroke through the bar's end, over 1.4 interlines tall
        for xx in range(max(0, x - 3), min(ink.shape[1], x + 4)):
            a = b = yc
            while a > 0 and ink[a - 1, xx]:
                a -= 1
            while b < H - 1 and ink[b + 1, xx]:
                b += 1
            if 1.4 * il <= b - a + 1 <= 3.5 * il:
                return True
        return False

    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if h > 0.9 * il:
            continue
        yc = int(ya + cents[i][1])
        # the "H" shape: thick bar with short vertical strokes at both ends
        if end_stroke(xa + x, yc) and end_stroke(xa + x + w - 1, yc):
            return True
    return False


def _has_stem(ink: np.ndarray, x: int, y: int, w: int, h: int, il: float) -> bool:
    """Does a stem (a vertical stroke of 2.5 interlines or more) touch the
    head at (x, y, w, h)? Every filled notehead has one; head-sized parts of
    letters in a tempo mark or a multi-bar rest's number don't."""
    H, W = ink.shape
    m = max(2, int(0.15 * il))
    L = int(2.5 * il)
    xa, xb = max(0, x - m), min(W, x + w + m)
    ya, yb = max(0, int(y - L - il)), min(H, int(y + h + L + il))
    crop = ink[ya:yb, xa:xb]
    if crop.shape[0] < L:
        return False
    stems = cv2.morphologyEx(crop, cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
    # the stem must reach the head's rows
    return bool(stems[max(0, y - ya - m):y - ya + h + m].any())


def _dtw(a: np.ndarray, b: np.ndarray) -> float:
    """DTW distance with local slopes between 1/3 and 3 (no long flat runs),
    normalised by path length. Row-vectorised: each row only needs earlier rows."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 1.0
    if max(n, m) > 3 * min(n, m) + 2:
        return float(abs(a.mean() - b.mean()) + 0.5)
    INF = 1e18
    C = np.abs(a[:, None] - b[None, :])
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        cand = np.full(m + 1, INF)
        for di, dj in ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1)):
            if i - di < 0:
                continue
            prev = D[i - di]
            cand[dj:] = np.minimum(cand[dj:], prev[:m + 1 - dj])
        D[i, 1:] = C[i - 1] + cand[1:]
    return float(D[n, m] / (n + m))


def count_distance(a: Fingerprint, b: Fingerprint) -> float:
    if a.empty and b.empty:
        return 0.0
    if a.empty or b.empty:
        return 1.5
    return abs(np.log((a.count + 1) / (b.count + 1)))


def full_distance(a: Fingerprint, b: Fingerprint) -> float:
    if a.empty and b.empty:
        # a rest is a rest, whatever it looks like (whole rest, "1" over a bar)
        return 2 * REST_BAR
    return 0.5 * count_distance(a, b) + PROFILE_WEIGHT * _dtw(np.array(a.profile), np.array(b.profile))


class Fingerprinter:
    """Fingerprints for regions of a document's staves (cached)."""

    def __init__(self, doc: Document):
        self.doc = doc
        self._masks: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def masks(self, page: int, interline: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (page, int(round(interline)))  # staves on a page may differ in size
        if key not in self._masks:
            ink = _ink(self.doc.image(page))
            self._masks[key] = (_noteheads(ink, interline, need_stem=True), _without_staff_lines(ink, interline), ink)
        return self._masks[key]

    @lru_cache(maxsize=None)
    def region(self, page: int, system: int, staff: int, x0: float, x1: float, line_start: bool) -> Fingerprint:
        st = self.doc.page(page).systems[system].staves[staff]
        il = st.interline
        if line_start and st.header_stop:
            x0 = max(x0, st.header_stop)
        heads, nolines, ink = self.masks(page, il)
        H, W = heads.shape
        xa, xb = int(x0), int(x1)
        if xb - xa < il:
            return Fingerprint(0, (0.0,))
        xm = (x0 + x1) / 2
        up, down = self._reach(page, st, xm)
        # notes on ledger lines: heads are counted further out than the
        # profile is taken (text and dynamics there would add noise)
        ha = int(max(0, st.y_top(xm) - up))
        hb = int(min(H, st.y_bottom(xm) + down))
        ya = int(max(0, st.y_top(xm) - min(up, PROFILE_REACH * il)))
        yb = int(min(H, st.y_bottom(xm) + min(down, PROFILE_REACH * il)))

        n, _, stats, _ = cv2.connectedComponentsWithStats(heads[ha:hb, xa:xb])
        top, bottom = st.y_top(xm), st.y_bottom(xm)
        count = 0
        for i in range(1, n):
            hx, hy, hw, hh, area = (int(v) for v in stats[i])
            if area < 0.3 * il * il:
                continue
            hx, hy = hx + xa, hy + ha
            yc = hy + hh / 2
            # well outside the staff, text is common (a tempo mark, the number
            # of a multi-bar rest): there, a head must have its stem
            if (yc < top - il or yc > bottom + il) and not _has_stem(ink, hx, hy, hw, hh, il):
                continue
            count += 1

        multirest = _has_multirest(ink, st, xa, xb)
        col = nolines[ya:yb, xa:xb].sum(axis=0) / il
        step = il / 2
        k = max(2, int(len(col) / step))
        edges = np.linspace(0, len(col), k + 1).astype(int)
        profile = tuple(float(col[a:b].mean()) if b > a else 0.0 for a, b in zip(edges, edges[1:]))
        # beamed notes have their heads; a multi-bar rest has at most one blob
        # that looks like one (from its number or the bar's thick ends)
        return Fingerprint(count, profile, multirest and count <= 1)

    def _reach(self, page: int, st, x: float) -> tuple[float, float]:
        """How far above/below the staff its notes may go: up to HEAD_REACH
        interlines, and never past 45% of the way to a neighbouring staff."""
        il = st.interline
        up = down = HEAD_REACH * il
        for sy in self.doc.page(page).systems:
            for other in sy.staves:
                if other is st:
                    continue
                if other.y_bottom(x) < st.y_top(x):
                    up = min(up, 0.45 * (st.y_top(x) - other.y_bottom(x)))
                elif other.y_top(x) > st.y_bottom(x):
                    down = min(down, 0.45 * (other.y_top(x) - st.y_bottom(x)))
        return up, down

    def bars(self, bars: list[Bar]) -> Fingerprint:
        """Fingerprint of consecutive bars on one line, taken as one region."""
        a, b = bars[0], bars[-1]
        return self.region(a.page, a.system, a.staff, a.x0, b.x1, a.line_start)


@dataclass
class Match:
    kind: str  # "1:1", "2:1", "1:2", "rest", "skip-part", "skip-score"
    part: list[int]  # indices into the part's bar list
    score: list[int]  # indices into the score staff's bar list
    cost: float

    @property
    def doubtful(self) -> bool:
        return self.kind.startswith("skip") or self.cost > DOUBTFUL


@dataclass
class Alignment:
    staff: int
    matches: list[Match]
    total: float
    part_bars: list[Bar] = field(repr=False)
    score_bars: list[Bar] = field(repr=False)

    @property
    def mean_cost(self) -> float:
        return self.total / max(1, len(self.score_bars))

    @property
    def doubtful(self) -> list[Match]:
        return [m for m in self.matches if m.doubtful]


def _same_line(bars: list[Bar]) -> bool:
    return all((b.page, b.system) == (bars[0].page, bars[0].system) for b in bars)


def align(
    part: Document, score: Document, staff: int,
    refine_around: Alignment | None = None,
    fp_part: Fingerprinter | None = None, fp_score: Fingerprinter | None = None,
) -> Alignment:
    """Align the part with score staff `staff`. Without `refine_around`, a
    fast pass on notehead counts over the whole grid; with it, the full
    distance in a band around that alignment's path."""
    P, S = part.bars(0), score.bars(staff)
    fp_p = fp_part or Fingerprinter(part)
    fp_s = fp_score or Fingerprinter(score)
    p1 = [fp_p.bars([b]) for b in P]
    s1 = [fp_s.bars([b]) for b in S]
    nP, nS = len(P), len(S)

    if refine_around is None:
        dist = count_distance
        allowed = None
    else:
        dist = full_distance
        lo = np.full(nP + 1, nS + 1)
        hi = np.full(nP + 1, -1)
        # path cells: (i, j) after each match
        i = j = 0
        cells = [(0, 0)]
        for m in refine_around.matches:
            i += len(m.part)
            j += len(m.score)
            cells.append((i, j))
        for ci, cj in cells:
            for di in range(-BAND, BAND + 1):
                ii = ci + di
                if 0 <= ii <= nP:
                    lo[ii] = min(lo[ii], cj - BAND)
                    hi[ii] = max(hi[ii], cj + BAND)
        allowed = (np.maximum(lo, 0), np.minimum(hi, nS))

    INF = float("inf")
    D = np.full((nP + 1, nS + 1), INF)
    back: dict[tuple[int, int], tuple[str, int, int, float]] = {}
    D[0, 0] = 0.0
    nonempty = np.concatenate([[0], np.cumsum([not f.empty for f in s1])])

    for i in range(nP + 1):
        j_range = range(nS + 1) if allowed is None else range(allowed[0][i], allowed[1][i] + 1)
        for j in j_range:
            if i == 0 and j == 0:
                continue
            best_cost, best_step = INF, None

            def consider(cost, step):
                nonlocal best_cost, best_step
                if cost < best_cost:
                    best_cost, best_step = cost, step

            if i and j and D[i - 1, j - 1] < INF:
                c = dist(p1[i - 1], s1[j - 1])
                consider(D[i - 1, j - 1] + c, ("1:1", i - 1, j - 1, c))
            if i >= 2 and j and D[i - 2, j - 1] < INF and _same_line(P[i - 2:i]):
                c = dist(fp_p.bars(P[i - 2:i]), s1[j - 1]) + MERGE
                consider(D[i - 2, j - 1] + c, ("2:1", i - 2, j - 1, c))
            if i and j >= 2 and D[i - 1, j - 2] < INF and _same_line(S[j - 2:j]):
                c = dist(p1[i - 1], fp_s.bars(S[j - 2:j])) + MERGE
                consider(D[i - 1, j - 2] + c, ("1:2", i - 1, j - 2, c))
            if i and p1[i - 1].empty:
                for k in range(2, min(MAX_REST, j) + 1):
                    if D[i - 1, j - k] == INF:
                        continue
                    c = REST_BAR * k + NOT_EMPTY * (nonempty[j] - nonempty[j - k])
                    if not p1[i - 1].multirest:
                        # an empty bar without the multi-bar-rest sign (a
                        # quarter-rest pickup, a cue bar) usually stands for one bar
                        c += PLAIN_REST * (k - 1)
                    consider(D[i - 1, j - k] + c, ("rest", i - 1, j - k, c))
            if i and D[i - 1, j] < INF:
                consider(D[i - 1, j] + SKIP, ("skip-part", i - 1, j, SKIP))
            if j and D[i, j - 1] < INF:
                consider(D[i, j - 1] + SKIP, ("skip-score", i, j - 1, SKIP))
            if best_step is not None:
                D[i, j], back[(i, j)] = best_cost, best_step

    matches = []
    i, j = nP, nS
    while (i, j) != (0, 0):
        kind, pi, pj, c = back[(i, j)]
        matches.append(Match(kind, list(range(pi, i)), list(range(pj, j)), float(c)))
        i, j = pi, pj
    matches.reverse()
    return Alignment(staff, matches, float(D[nP, nS]), P, S)


def find_staff(part: Document, score: Document, candidates: list[int] | None = None) -> list[Alignment]:
    """Fast alignment against each candidate staff; best first."""
    fp_p = Fingerprinter(part)
    fp_s = Fingerprinter(score)
    n = score.staves_per_system
    results = [align(part, score, k, fp_part=fp_p, fp_score=fp_s) for k in (candidates or range(n))]
    return sorted(results, key=lambda a: a.mean_cost)


def match_part(part: Document, score: Document, staff: int | None = None) -> tuple[Alignment, list[Alignment]]:
    """Pick the staff (unless given) and return the refined alignment, plus
    the fast alignments of all candidate staves (for reporting)."""
    fp_p, fp_s = Fingerprinter(part), Fingerprinter(score)
    ranked = find_staff(part, score, [staff] if staff is not None else None)
    refined = align(part, score, ranked[0].staff, refine_around=ranked[0], fp_part=fp_p, fp_score=fp_s)
    return refined, ranked
