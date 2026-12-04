"""Remove cue notes from the part before pasting.

Parts often print another instrument's notes in small type while the player
rests ("Clv.", "Hautbois"), so the entry can be heard coming. In the score
these bars are rests on the part's staff, and the other instrument's notes
are on its own staff already, so the cue is only clutter there.

A cue note's head is clearly smaller than the part's usual heads (0.6-0.8
of their area; a grace note's is smaller still).

- A part bar whose notes are all cue-sized, matched to a score bar with no
  notes on the part's staff, is a cue bar: the score's own bar (its rests)
  is kept, and only the part's clef and key are pasted at a line start.
- In a bar where the player also plays, a cue group (a connected shape:
  notes with their stems and beam, all heads small) is erased, with the
  small shapes that belong to it: its accidentals, dots and slurs. The
  part's own grace notes are smaller still, so a group of those is kept
  when a normal note follows right after it; any group is kept when the
  score's staff has notes at the same place in the bar. Where a group was
  erased, the score's rests at that place are put in (see score_rests), so
  the bar still shows when the player comes in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .barlines import _ink
from .document import Document
from .layout import Bar, Staff
from .match import Alignment

SMALL = 0.84  # largest cutoff for cue heads (head area relative to the part's usual head; cues ~0.6-0.8)
GRACE = 0.5  # and below which it is a grace note's


@dataclass
class _Head:
    x: int
    y: int
    w: int
    h: int
    area: int


def _line_mask(shape: tuple[int, int], st: Staff, ink: np.ndarray) -> np.ndarray:
    """The staff lines' own pixels: long horizontal runs near the 5 lines."""
    il = st.interline
    long = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(15, int(3 * il))), np.uint8))
    near = np.zeros(shape, np.uint8)
    xs = np.arange(int(st.left), int(st.right) + 1, 8)
    t = max(2, int(0.15 * il))
    for line in st.lines:
        lx, ly = zip(*line)
        ys = np.interp(xs, lx, ly)
        for x, y in zip(xs, ys):
            near[max(0, int(y) - t):int(y) + t + 1, x:x + 8] = 1
    return long & near


def _filled(ink: np.ndarray, il: float) -> np.ndarray:
    """Ink with small enclosed holes filled: a hollow (half) note's head
    measures as big as a solid one."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    holes = np.zeros(n, bool)
    # a half note's hole is compact; the space under a slur is long and flat
    holes[1:] = ((stats[1:, cv2.CC_STAT_AREA] <= 0.8 * il * il)
                 & (stats[1:, cv2.CC_STAT_WIDTH] <= 1.3 * il) & (stats[1:, cv2.CC_STAT_HEIGHT] <= 1.0 * il))
    return ink | holes[lab].astype(ink.dtype)


def _heads(ink: np.ndarray, il: float) -> list[_Head]:
    """Noteheads of any size from a grace note's up: blobs left by an
    opening smaller than a cue head, that have a stem."""
    ink = _filled(ink, il)
    k = max(3, int(0.45 * il)) | 1
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(opened)
    # a stem of 2 interlines or more: longer than the strokes of a digit or a rest
    stems = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(5, int(2.0 * il)), 1), np.uint8))
    side = max(2, int(0.2 * il))
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (0.4 * il <= w <= 1.8 * il and 0.4 * il <= h <= 1.5 * il and area >= 0.15 * il * il):
            continue
        if w < 0.7 * h:  # heads are round or wider than tall (a grace note's slanted); letters often aren't
            continue
        if area / float(w * h) > 0.9:  # a filled block: a rest, a beam end
            continue
        if not _stem_side(stems, x, y, w, h, il):
            continue
        out.append(_Head(int(x), int(y), int(w), int(h), int(area)))
    return out


def _stem_side(stems: np.ndarray, x: int, y: int, w: int, h: int, il: float) -> bool:
    """A head's stem goes up from its right side or down from its left side,
    one of the two. A flat's stroke goes up on the left, a natural's and a
    sharp's go both ways: those are not heads."""
    H, W = stems.shape
    s = max(2, int(0.25 * il))
    reach = int(1.0 * il)

    def has(xa: int, xb: int, ya: int, yb: int) -> bool:
        return bool(stems[max(0, ya):min(H, yb), max(0, xa):min(W, xb)].any())

    left, right = (x - s, x + s), (x + w - s, x + w + s)
    up, down = (y - reach, y + h // 3), (y + h - h // 3, y + h + reach)
    right_up, left_down = has(*right, *up), has(*left, *down)
    left_up, right_down = has(*left, *up), has(*right, *down)
    return (right_up != left_down) and not left_up and not right_down


def _cue_cutoff(ratios: list[float]) -> float | None:
    """Head size (relative to the usual head) below which a head is a cue
    head: the dip between a group of small heads and the normal ones. None
    when the part has no such group (its sizes just spread, as in a curved
    phone scan)."""
    bins = np.arange(0.5, 1.0001, 0.05)
    counts, _ = np.histogram(ratios, bins=bins)
    # the dip: the emptiest bin between 0.6 and 0.9 (the first, on a tie)
    lo = int(round((0.6 - 0.5) / 0.05))
    hi = int(round((0.9 - 0.5) / 0.05))
    v = lo + int(np.argmin(counts[lo:hi]))
    below = counts[:v]
    if below.sum() < 10 or counts[v] > 0.25 * below.max():
        return None
    return min(SMALL, float(bins[v + 1]))


def _usual_head(part: Document) -> float:
    areas = []
    for p in part.pages:
        if not p.systems:
            continue
        il = p.systems[0].staves[0].interline
        areas += [h.area / (il * il) for h in _heads(_ink(part.image(p.number)), il)]
    return float(np.median(areas)) if areas else 0.0


def _score_x(al: Alignment, part: Document, score: Document, bar_index: int, x: float) -> list[tuple[int, float, Bar]]:
    """Where part x (in part bar bar_index) falls in the score: (page, x, score bar)."""
    for m in al.matches:
        if bar_index not in m.part or not m.score:
            continue
        pb = [al.part_bars[i] for i in m.part]
        sb = [al.score_bars[j] for j in m.score]
        p0 = pb[0].x0 if not pb[0].line_start else (part.staff(pb[0]).header_stop or pb[0].x0)
        s0 = sb[0].x0 if not sb[0].line_start else (score.staff(sb[0]).header_stop or sb[0].x0)
        if len({b.page for b in sb}) > 1:
            return []
        f = (x - p0) / max(1.0, pb[-1].x1 - p0)
        f = min(1.0, max(0.0, f))
        sx = s0 + f * (sb[-1].x1 - s0)
        bar = next((b for b in sb if b.x0 <= sx <= b.x1), sb[0])
        return [(sb[0].page, sx, bar)]
    return []


@dataclass
class Cues:
    bars: set[int]  # part bars that are all cue, over a score bar of rests: keep the score's
    groups: int  # cue groups erased in bars the player shares with the cue
    spans: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # part bar: erased x ranges


@dataclass
class _Line:
    """One part line's shapes (staff lines left out) and their noteheads."""
    page: int
    system: int
    st: Staff
    x0: int
    y0: int
    y1: int
    shapes: np.ndarray
    lab: np.ndarray
    stats: np.ndarray
    small: np.ndarray  # small heads per shape
    large: np.ndarray  # normal heads per shape
    heads: list[tuple[_Head, int, bool]]  # head, its shape, is small


def _line(part: Document, page: int, si: int, usual: float, cutoff: float = SMALL) -> _Line:
    p = part.page(page)
    ink = _ink(part.image(page))
    st = p.systems[si].staves[0]
    il = st.interline
    # this staff's band: halfway to the neighbouring part lines
    up = (st.top - p.systems[si - 1].staves[0].bottom) / 2 if si > 0 else 6 * il
    dn = (p.systems[si + 1].staves[0].top - st.bottom) / 2 if si + 1 < len(p.systems) else 6 * il
    y0, y1 = max(0, int(st.top - up)), int(st.bottom + dn)
    x0, x1 = int(st.left), int(st.right) + 1
    band = ink[y0:y1, x0:x1]
    shapes = band & (1 - _line_mask(ink.shape, st, ink)[y0:y1, x0:x1])
    # heads cut by a staff line are joined again
    joined = cv2.morphologyEx(shapes, cv2.MORPH_CLOSE, np.ones((2 * max(2, int(0.15 * il)) + 3, 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    stems = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((max(5, int(2.0 * il)), 1), np.uint8))
    has_stem = np.zeros(n, bool)
    has_stem[np.unique(lab[stems > 0])] = True
    small = np.zeros(n, int)
    large = np.zeros(n, int)
    heads = []
    long = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((1, max(5, int(1.2 * il))), np.uint8))
    for h in _heads(band, il):
        # a note beyond the first space outside the staff stands on ledger
        # lines (a dynamic's "p" doesn't)
        cx, cy = x0 + h.x + h.w / 2, y0 + h.y + h.h / 2
        if any(side * (cy - edge) > 1.25 * il
               and not long[max(0, int(edge + side * il) - y0 - 3):int(edge + side * il) - y0 + 4,
                            max(0, h.x - 3):h.x + h.w + 3].any()
               for edge, side in ((st.y_top(cx), -1), (st.y_bottom(cx), 1))):
            continue
        # the shape with a stem covering most of the head (not a ledger
        # line or a slur through it)
        ids, counts = np.unique(lab[h.y:h.y + h.h, h.x:h.x + h.w], return_counts=True)
        counts[(ids == 0) | ~has_stem[ids]] = 0
        if not counts.max():
            continue
        i = int(ids[counts.argmax()])
        is_small = h.area / (il * il) < cutoff * usual
        if is_small:
            small[i] += 1
        else:
            large[i] += 1
        heads.append((h, i, is_small))
    return _Line(page, si, st, x0, y0, y1, shapes, lab, stats, small, large, heads)


def header_end(img: np.ndarray, st: Staff, x1: float) -> float:
    """End of a line's clef, key and time signature: after the detected
    clef, narrow symbols follow close together (accidentals, digits); the
    music starts after the first wider gap."""
    il = st.interline
    x = st.header_stop or st.left + 3 * il
    xm = int(x)
    ya, yb = int(st.y_top(xm) - 0.5 * il), int(st.y_bottom(xm) + 0.5 * il)
    ink = _ink(img[max(0, ya):yb, int(x):int(x1)])
    sums = ink.sum(axis=0)
    if not sums.size:
        return x
    # a column with only the staff lines (uneven in a scan) is the common one
    cols = sums > np.percentile(sums, 30) + max(2, 0.3 * il)
    # one symbol may have a thin break in it
    cols = cv2.morphologyEx(cols.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))[0] > 0
    top = int(st.y_top(xm)) - max(0, ya)
    mid = top + int(2 * il)
    bot = top + int(4 * il)

    def time_signature(a: int, b: int) -> bool:
        # two digits stacked: wide ink rows in both halves of the staff
        # (a note has them only around its head)
        wide = (ink[:, a:b].sum(axis=1) >= 0.6 * il)
        return wide[top:mid].sum() >= 0.8 * il and wide[mid:bot].sum() >= 0.8 * il

    end, i, n = x, 0, len(cols)
    while i < n:
        j = i
        while j < n and not cols[j]:
            j += 1
        if j >= n:
            break
        k = j
        while k < n and cols[k]:
            k += 1
        if k - j > 2.2 * il or k > 8 * il:
            break  # too wide for an accidental or a digit, or too far
        if (j - i) > 1.6 * il and not ((j - i) <= 3 * il and time_signature(j, k)):
            break  # a wide gap: the music starts
        end = x + k
        i = k
    return end


def _band(score: Document, page: int, st: Staff, x: float) -> tuple[int, int]:
    """Rows of a score staff's own notes at x: up to 2 interlines out (a
    neighbour's high or low notes reach further into the gap), and not past
    halfway to the neighbouring staves."""
    il = st.interline
    up, down = st.y_top(x) - 2 * il, st.y_bottom(x) + 2 * il
    for sy in score.page(page).systems:
        if st in sy.staves:
            k = sy.staves.index(st)
            if k > 0:
                up = max(up, (sy.staves[k - 1].y_bottom(x) + st.y_top(x)) / 2)
            if k + 1 < len(sy.staves):
                down = min(down, (st.y_bottom(x) + sy.staves[k + 1].y_top(x)) / 2)
    return int(up), int(down)


def remove_cues(part: Document, score: Document, al: Alignment, log: list | None = None,
                kept: list | None = None) -> Cues:
    """Find cue bars, and erase cue groups from the other bars of the part's
    page images (in place)."""
    usual = _usual_head(part)
    if not usual:
        return Cues(set(), 0)
    spans: dict[int, list[tuple[float, float]]] = {}
    score_heads: dict[tuple[int, int], np.ndarray] = {}

    def score_has_heads(page: int, st: Staff, x0: float, x1: float, margin: float) -> bool:
        key = (page, int(round(st.interline)))
        if key not in score_heads:
            # any size: the score may print the player's grace notes small too
            mask = np.zeros(score.image(page).shape, np.uint8)
            for h in _heads(_ink(score.image(page)), st.interline):
                mask[h.y:h.y + h.h, h.x:h.x + h.w] = 1
            score_heads[key] = mask
        xm = (x0 + x1) / 2
        ya, yb = _band(score, page, st, xm)
        return bool(score_heads[key][max(0, ya):yb, max(0, int(x0 - margin)):int(x1 + margin)].any())

    bar_of = {(b.page, b.system, b.index): i for i, b in enumerate(al.part_bars)}

    def bar_at(ln: _Line, x: float) -> int | None:
        if x < (ln.st.header_stop or ln.st.left + 3 * ln.st.interline):
            return None  # the clef, key or time signature at the line start
        return bar_of.get((ln.page, ln.system, sum(1 for b in ln.st.barlines if b[1] < x)))

    lines = [_line(part, p.number, si, usual) for p in part.pages for si in range(len(p.systems))]
    ratios = [h.area / (ln.st.interline ** 2) / usual for ln in lines for h, _, _ in ln.heads]
    cutoff = _cue_cutoff(ratios)
    if cutoff is None:
        return Cues(set(), 0)  # no distinct small heads: no cues
    if cutoff != SMALL:
        lines = [_line(part, ln.page, ln.system, usual, cutoff) for ln in lines]

    # cue bars: only small heads in the part, no notes in the score
    n_small: dict[int, int] = {}
    n_large: dict[int, int] = {}
    for ln in lines:
        for h, _, is_small in ln.heads:
            k = bar_at(ln, ln.x0 + h.x + h.w / 2)
            if k is not None:
                d = n_small if is_small else n_large
                d[k] = d.get(k, 0) + 1
    cue_bars: set[int] = set()
    for m in al.matches:
        if not m.part or not m.score or m.kind == "rest":
            continue
        if not any(n_small.get(k) for k in m.part) or any(n_large.get(k) for k in m.part):
            continue
        sb = [al.score_bars[j] for j in m.score]
        if any(score_has_heads(b.page, score.staff(b),
                               header_end(score.image(b.page), score.staff(b), b.x1) if b.line_start else b.x0,
                               b.x1, 0)
               for b in sb):
            continue
        cue_bars.update(m.part)

    erased = 0
    for ln in lines:
        st, il, x0, lab, stats = ln.st, ln.st.interline, ln.x0, ln.lab, ln.stats
        small, large = ln.small, ln.large
        big = [h for h, _, s in ln.heads if not s]  # normal heads
        last_small: dict[int, _Head] = {}
        for h, i, s in ln.heads:
            if s and (i not in last_small or h.x > last_small[i].x):
                last_small[i] = h
        cue = []
        for i in range(1, len(stats)):
            if not small[i] or large[i]:
                continue
            g = last_small[i]
            if (g.area / (il * il) < GRACE * usual
                    and any(-0.2 * il <= b.x - (g.x + g.w) <= 3 * il and abs(b.y - g.y) <= 4 * il for b in big)):
                if kept is not None:
                    kept.append(("grace", ln.page, tuple(int(v) for v in stats[i][:4]), x0, ln.y0))
                continue  # a grace note, right before the note it leads to
            bx, by, bw, bh, _ = stats[i]
            k = bar_at(ln, x0 + bx + bw / 2)
            if k is None or k in cue_bars or bh > 10 * il or x0 + bx < (st.header_stop or 0):
                continue
            if any(b[0] - 2 <= x0 + bx + bw and x0 + bx <= b[1] + 2 for b in st.barlines):
                continue  # touches a barline
            where = _score_x(al, part, score, k, x0 + bx)
            where2 = _score_x(al, part, score, k, x0 + bx + bw)
            if not where or not where2:
                continue
            spage, sa, sbar = where[0]
            sb_ = where2[0][1]
            # positions in a bar differ a little between part and score
            margin = score.staff(sbar).interline
            if score_has_heads(spage, score.staff(sbar), sa, sb_, margin):
                if kept is not None:
                    kept.append(("score", ln.page, tuple(int(v) for v in stats[i][:4]), x0, ln.y0))
                continue  # the player's own notes (grace notes) are there
            cue.append(i)
            spans.setdefault(k, []).append((x0 + bx, x0 + bx + bw))
            if log is not None:
                log.append((ln.page, (x0 + bx, ln.y0 + by, bw, bh), spage, (sa, sb_), sbar))
        if not cue:
            continue
        erase = np.isin(lab, cue)
        # what belongs to the group: shapes without heads beside or over it
        boxes = [stats[i] for i in cue]
        keepers = {i for i in range(1, len(stats)) if large[i]}
        for j in range(1, len(stats)):
            if j in cue or small[j] or large[j]:
                continue
            jx, jy, jw, jh, ja = stats[j]
            # a staccato or duration dot (not a speck left of a staff line)
            dot = 0.15 * il <= jw <= 0.6 * il and 0.15 * il <= jh <= 0.6 * il and ja >= 0.04 * il * il
            accidental = jw <= 1.6 * il and 1.5 * il <= jh <= 3.2 * il
            grace = jw <= 2.5 * il and 1.5 * il <= jh <= 3.6 * il  # leading into the cue, with its slur
            slur = (jw >= 3 * il and jh <= 2.5 * il) or (
                jw >= 1.2 * il and jh <= 1.2 * il and ja < 0.35 * jw * jh)  # a short one: thin
            if not (dot or accidental or grace or slur):
                continue  # text, signs, ledger lines: left alone
            if jh > 3.7 * il or any(b[0] - 2 <= x0 + jx + jw and x0 + jx <= b[1] + 2 for b in st.barlines):
                continue  # a barline
            for bx, by, bw, bh, _ in boxes:
                if any(min(bx, jx) <= b[0] - x0 <= max(bx + bw, jx + jw) for b in st.barlines):
                    continue  # in another bar
                lead = grace and bx - 2 * il <= jx < bx and jx + jw <= bx + 1.5 * il
                if lead:
                    pass  # a grace note just before the group
                elif accidental and not (bx - 2.5 * il <= jx and jx + jw <= bx + 0.5 * il):
                    continue  # an accidental stands left of its note (a chord's, staggered)
                elif not (dot or slur or accidental):
                    continue
                # a staccato dot sits right by the head; a grace note stands higher
                reach = 1.0 * il if dot else 2.5 * il if lead else 1.5 * il
                right = 1.5 * il if dot else 0.8 * il  # a duration dot stands right of the head
                if (bx - 2.5 * il <= jx and jx + jw <= bx + bw + right
                        and by - reach <= jy and jy + jh <= by + bh + reach):
                    if not any(stats[q][0] < jx + jw and jx < stats[q][0] + stats[q][2] for q in keepers):
                        erase |= lab == j
                    break
        img = part.image(ln.page)
        sub = img[ln.y0:ln.y1, x0:x0 + erase.shape[1]]
        gone = (erase & (ln.shapes > 0)).astype(np.uint8)
        # with the light rim around the erased ink, but not the staff lines'
        rim = cv2.dilate(gone, np.ones((3, 3), np.uint8)) > 0
        lines = cv2.dilate(_line_mask(img.shape, st, _ink(img))[ln.y0:ln.y1, x0:x0 + erase.shape[1]],
                           np.ones((3, 1), np.uint8)) > 0
        sub[(gone > 0) | (rim & ~lines & (sub >= 128))] = 255
        erased += len(cue)
    return Cues(cue_bars, erased, spans)


def score_rests(score: Document, page: int, st: Staff, xa: float, xb: float,
                ca: float, cb: float) -> list[tuple[int, int, np.ndarray]]:
    """The rests on a score staff between xa and xb (the bar) whose middle
    is between ca and cb, each with its dot: shapes on the staff with no
    notehead, no hole (a sharp, a flat), not standing just left of a head
    (an accidental), not long (a slur, a stem). Each as (y, x, mask) of its
    box on the page."""
    img = score.image(page)
    ink = _ink(img)
    il = st.interline
    xm = (xa + xb) / 2
    y0, y1 = max(0, int(st.y_top(xm) - 1.0 * il)), int(st.y_bottom(xm) + 1.0 * il)
    x0, x1 = max(0, int(xa)), int(xb)
    if x1 - x0 < 2:
        return []
    band = ink[y0:y1, x0:x1]
    # staff lines out: near a line, ink only a line's thickness tall (an
    # uneven scanned line leaves bits that _line_mask misses)
    near = np.zeros(ink.shape, bool)
    xs = np.arange(x0, x1 + 1, 4)
    t = max(2, int(0.3 * il))
    for line in st.lines:
        lx, ly = zip(*line)
        for x, y in zip(xs, np.interp(xs, lx, ly)):
            near[max(0, int(y) - t):int(y) + t + 1, x:x + 4] = True
    tall = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((max(3, int(0.45 * il)), 1), np.uint8))
    shapes = band & ~(near[y0:y1, x0:x1] & (tall == 0))
    joined = cv2.morphologyEx(shapes, cv2.MORPH_CLOSE, np.ones((2 * t + 3, 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(joined)
    # heads seen with some room around the range (an accidental's note)
    wa, wb = max(0, x0 - int(3 * il)), x1 + int(3 * il)
    heads = [(h.x + wa - x0, h.y, h.w, h.h) for h in _heads(ink[y0:y1, wa:wb], il)]
    head_mask = np.zeros(lab.shape, bool)
    for hx, hy, hw, hh in heads:
        head_mask[max(0, hy):hy + hh, max(0, hx):max(0, hx + hw)] = True
    with_head = set(np.unique(lab[head_mask]).tolist())
    rests = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if i in with_head or x == 0 or x + w >= lab.shape[1] or y == 0 or y + h >= lab.shape[0]:
            continue  # a note, or cut off by the range: not whole
        if not ca <= x0 + x + w / 2 <= cb:
            continue
        # a quarter or eighth rest is tall; a half or whole rest a block
        if not ((1.0 * il <= h <= 3.6 * il and 0.3 * il <= w <= 1.8 * il and area >= 0.25 * w * h)
                or (0.3 * il <= h <= 0.8 * il and 0.8 * il <= w <= 1.8 * il and area >= 0.7 * w * h)):
            continue
        comp = np.pad((lab[y:y + h, x:x + w] == i).astype(np.uint8), 1)
        nb, blab = cv2.connectedComponents(1 - comp, connectivity=4)
        if ((blab > 0) & (blab != blab[0, 0])).sum() >= 0.03 * il * il:
            continue  # encloses a hole: an accidental
        # (on the ink with the staff lines, which cut a thin stroke)
        kh = max(5, int(1.6 * il), int(0.6 * h))
        strokes = cv2.morphologyEx(np.pad(band[y:y + h, x:x + w], ((kh, kh), (0, 0))), cv2.MORPH_OPEN,
                                   np.ones((kh, 1), np.uint8))
        ns, slab = cv2.connectedComponents(strokes)
        spans = [np.nonzero((slab == k).any(axis=1))[0] for k in range(1, ns)]
        if any(min(a[-1], b[-1]) - max(a[0], b[0]) >= 0.5 * h
               for k, a in enumerate(spans) for b in spans[k + 1:]):
            continue  # two upright strokes side by side: a sharp, a natural
        if any(0 <= hx - (x + w) <= 2 * il and abs(hy + hh / 2 - (y + h / 2)) <= 1.5 * il
               for hx, hy, hw, hh in heads):
            continue  # an accidental before its note
        rests.append(i)
    # dots, also one touching a staff line: what a small disc leaves
    d = max(3, int(0.3 * il)) | 1
    blobs = cv2.morphologyEx(band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    nd, dlab, dstats, _ = cv2.connectedComponentsWithStats(blobs)
    out = []
    for r in rests:
        rx, ry, rw, rh, _ = stats[r]
        # with the bits that lay on a staff line (an eighth rest's flag)
        k = max(3, int(0.35 * il)) | 1
        m = cv2.dilate((lab == r).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & (band > 0)
        slack = 0.7 * il if rh < il else 0  # a half rest's dot stands in the space by the line
        for i in range(1, nd):  # a dotted rest's dot, level with it
            x, y, w, h, _ = dstats[i]
            if (0.25 * il <= w <= 0.7 * il and 0.25 * il <= h <= 0.7 * il
                    and 0.1 * il <= x - (rx + rw) <= 1.5 * il and ry - slack <= y + h / 2 <= ry + rh + slack):
                m |= cv2.dilate((dlab == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (band > 0)
        ys, xs_ = np.nonzero(m)
        ya, yb, xa_, xb_ = ys.min(), ys.max() + 1, xs_.min(), xs_.max() + 1
        out.append((y0 + ya, x0 + xa_, m[ya:yb, xa_:xb_]))
    return out
