"""Paste the part's bars over the matching staff of the score.

Each part bar (or group of bars, for 2:1 / 1:2 matches) is warped so that its
five staff lines land exactly on the score staff's lines, and stretched to the
score bar's width. Content above and below the staff (ledger-line notes,
dynamics, slurs) comes along up to halfway to the neighbouring staves; a shape
crossing that halfway line is pasted whole if it is the part's (a high note
and its accidental, not reaching the neighbouring staff), and a score shape
crossing it is kept if it reaches the neighbouring staff (a piano beam).

Line starts: a score line begins with clef + key signature. The part's clef
and written key signature are put in front of the bar: taken from the part
line the bar belongs to (or kept as is, if the part bar also starts a line).

Bars that are rests on both sides (incl. multi-bar rests) are left untouched:
a rest looks the same in any key.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .document import Document
from .layout import Bar, Staff
from .barlines import _ink, _without_staff_lines, is_barline
from .match import Alignment, Fingerprinter, Match, full_distance
from .cues import Cues, _line_mask, header_end, score_rests

PAD = 2  # pixels kept clear next to the score's barlines
INK = 160  # grey level below which a pixel is ink


@dataclass
class Space:
    """Interlines above the top line / below the bottom line: replaced
    (up/down, halfway to the neighbouring staves) and reachable by shapes
    crossing that line (far_up/far_down, up to the neighbours' outer lines)."""
    up: float
    down: float
    far_up: float = 0.0
    far_down: float = 0.0


def _space(score: Document, bar: Bar) -> Space:
    """Half the gap to the neighbouring staves (or 5 interlines at a system edge)."""
    sys = score.page(bar.page).systems[bar.system]
    st = sys.staves[bar.staff]
    il = st.interline
    xm = (bar.x0 + bar.x1) / 2
    up = down = 5.0
    far_up = far_down = 5.0
    if bar.staff > 0:
        gap = (st.y_top(xm) - sys.staves[bar.staff - 1].y_bottom(xm)) / il
        up, far_up = gap / 2, gap - 0.3
    if bar.staff + 1 < len(sys.staves):
        gap = (sys.staves[bar.staff + 1].y_top(xm) - st.y_bottom(xm)) / il
        down, far_down = gap / 2, gap - 0.3
    up, down = min(up, 6.0), min(down, 6.0)
    return Space(up, down, max(up, min(far_up, 12.0)), max(down, min(far_down, 12.0)))


def _strip(doc: Document, st: Staff, page: int, x0: float, x1: float, space: Space, il_out: float) -> np.ndarray:
    """Part region x0..x1 warped into a horizontal strip with straight staff
    lines at interline il_out, top line at y = space.far_up * il_out."""
    il = st.interline
    scale = il_out / il
    w_out = max(1, int(round((x1 - x0) * scale)))
    h_out = int(round((space.far_up + 4 + space.far_down) * il_out))
    src = np.float32([[x0, st.y_top(x0)], [x1, st.y_top(x1)], [x0, st.y_bottom(x0)]])
    top = space.far_up * il_out
    dst = np.float32([[0, top], [w_out, top], [0, top + 4 * il_out]])
    m = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(
        doc.image(page), m, (w_out, h_out), flags=cv2.INTER_AREA, borderValue=255,
    )


def _place(canvas: np.ndarray, strip: np.ndarray, st: Staff, tx0: float, tx1: float, space: Space) -> None:
    """Warp the strip onto the score: its staff lines onto st's, x range tx0..tx1."""
    il = st.interline
    h, w = strip.shape
    top = space.far_up * il
    src = np.float32([[0, top], [w, top], [0, top + 4 * il]])
    dst = np.float32([[tx0, st.y_top(tx0)], [tx1, st.y_top(tx1)], [tx0, st.y_bottom(tx0)]])
    m = cv2.getAffineTransform(src, dst)
    H, W = canvas.shape
    warped = cv2.warpAffine(strip, m, (W, H), flags=cv2.INTER_LINEAR, borderValue=255)
    # region to replace: between the barlines, from halfway-up to halfway-down
    xa, xb = int(np.ceil(tx0)) + PAD, int(np.floor(tx1)) - PAD
    xm = (tx0 + tx1) / 2
    ya = int(st.y_top(xm) - space.up * il)
    yb = int(st.y_bottom(xm) + space.down * il)
    ya, yb = max(0, ya), min(H, yb)
    Ya = max(0, int(st.y_top(xm) - space.far_up * il))
    Yb = min(H, int(st.y_bottom(xm) + space.far_down * il))
    if xb <= xa:
        return
    old = canvas[Ya:Yb, xa:xb]
    new = warped[Ya:Yb, xa:xb]
    out = old.copy()
    out[ya - Ya:yb - Ya] = new[ya - Ya:yb - Ya]
    # the gaps between this staff and its neighbours, staff lines excluded
    gaps = []
    if ya > Ya:
        gaps.append((0, int(st.y_top(xm) - 0.5 * il) - Ya, ya - Ya, -1))
    if Yb > yb:
        gaps.append((int(st.y_bottom(xm) + 0.5 * il) - Ya, Yb - Ya, yb - Ya, 1))
    # rows within ~1.2 interlines of the neighbouring staff: a shape reaching
    # them is the neighbour's (its high notes, their beam)
    reach = max(2, int(0.9 * il))
    for g0, g1, edge, side in gaps:
        if g1 - g0 < 3:
            continue
        rows = np.arange(g0, g1)[:, None]
        beyond = (rows < edge) if side < 0 else (rows >= edge)  # the neighbour's side
        at_neighbour = (rows < g0 + reach) if side < 0 else (rows >= g1 - reach)
        sub = out[g0:g1]

        inner = (rows >= g1 - 2) if side < 0 else (rows < g0 + 2)  # next to the staff

        def crossing(img):
            n, lab = cv2.connectedComponents((img[g0:g1] < INK).astype(np.uint8))
            for i in range(1, n):
                comp = lab == i
                far = int((comp & beyond).sum())
                near = int(comp.sum()) - far
                if far and near:  # crosses the halfway line
                    yield comp, bool((comp & at_neighbour).any()), bool((comp & inner).any())

        def boxes_near(comp, il):
            """Other shapes beside comp (its accidental, dot): box grown by ~1 interline."""
            ys, xs = np.nonzero(comp)
            m = int(1.2 * il)
            return ys.min() - m // 2, ys.max() + m // 2, xs.min() - m, xs.max() + m

        # the part's notes crossing the line (a high note on ledger lines, its
        # stem reaching into the staff) are pasted whole, with the shapes
        # right beside them (accidentals); unless they reach the neighbouring
        # staff. Text and dynamics stay cut, as the score's own are left there
        paste = np.zeros(sub.shape, bool)
        n, lab = cv2.connectedComponents((new[g0:g1] < INK).astype(np.uint8))
        notes = [comp for comp, neighbours, attached in crossing(new) if attached and not neighbours]
        for comp in notes:
            paste |= comp & beyond
            y0, y1, x0, x1 = boxes_near(comp, il)
            near_ids = np.unique(lab[max(0, y0):max(0, y1), max(0, x0):max(0, x1)])
            for i in near_ids[near_ids > 0]:
                other = lab == i
                ys, xs = np.nonzero(other)
                if (other & at_neighbour).any() or xs.max() - xs.min() > 2.5 * il:
                    continue
                paste |= other & beyond
        # the score's own notes for this staff, cut at the line, would show
        # under the pasted ones: clear them where they land
        landing = cv2.dilate(paste.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        keep = np.zeros(sub.shape, bool)
        for comp, neighbours, attached in crossing(old):
            if neighbours:
                keep |= comp & ~beyond  # the neighbour's (its notes' beam)
            elif attached and (comp & beyond & landing).any():
                sub[comp & beyond] = 255
        sub[paste] = np.minimum(sub[paste], new[g0:g1][paste])
        sub[keep] = np.minimum(sub[keep], old[g0:g1][keep])
    canvas[Ya:Yb, xa:xb] = out


def _part_header(part: Document, bar: Bar) -> tuple[Staff, float, float]:
    st = part.staff(bar)
    return st, st.left, st.header_stop or st.left + 3 * st.interline


def _stroke_candidates(part: Document, bar: Bar, x0: float, x1: float) -> list[float]:
    """Full-staff-height strokes inside a part bar that don't run past the
    staff: missed barlines, but also some stems (the caller decides)."""
    st = part.staff(bar)
    il = st.interline
    ink = _ink(part.image(bar.page))
    nolines = _without_staff_lines(ink, il)
    nohead = np.zeros_like(ink)
    out: list[float] = []
    for x in range(int(x0 + 2 * il), int(x1 - 2 * il)):
        yt, yb = int(st.y_top(x)), int(st.y_bottom(x)) + 1
        if ink[yt:yb, x].mean() < 0.9:
            continue
        if out and x - out[-1] < 0.5 * il:
            continue
        if is_barline(ink, nolines, nohead, st, x, x):
            out.append(float(x))
    return out


def _split(score: Document, part: Document, fps: Fingerprinter, fpp: Fingerprinter,
           sb: list[Bar], pb: Bar, p_x0: float, p_x1: float) -> list[float] | None:
    """One part bar matched to several score bars: usually a barline the
    detector missed in the part. Find it among the full-height strokes of the
    part bar: the split whose pieces best fit their score bars (notehead
    count and ink profile, as in matching). Returns the part x positions of
    the boundaries, or None."""
    cands = _stroke_candidates(part, pb, p_x0, p_x1)
    if len(cands) < len(sb) - 1:
        return None
    target = [fps.bars([b]) for b in sb]

    def piece(a: float, b: float):
        return fpp.region(pb.page, pb.system, pb.staff, a, b, False)

    # boundaries one at a time, left to right (k is almost always 2)
    cuts: list[float] = []
    start = p_x0
    for i in range(len(sb) - 1):
        options = [c for c in cands if c > start]
        scored = []
        for c in options:
            rest_fp = piece(c, p_x1)
            remaining = fps.bars(sb[i + 1:])
            cost = full_distance(piece(start, c), target[i]) + full_distance(rest_fp, remaining)
            scored.append((cost, c))
        if not scored:
            return None
        cost, c = min(scored)
        cuts.append(c)
        start = c
    return cuts


def compose_match(score: Document, part: Document, al: Alignment, m: Match, canvas: dict[int, np.ndarray],
                  fps: Fingerprinter | None = None, fpp: Fingerprinter | None = None,
                  cues: Cues | None = None) -> str:
    """Paste one match into the score page canvases. Returns what was done."""
    cue_bars = cues.bars if cues else set()
    spans = [s for i in m.part for s in (cues.spans.get(i, []) if cues else [])]
    if not m.part or not m.score:
        return "unmatched"
    sb = [al.score_bars[j] for j in m.score]
    pb = [al.part_bars[i] for i in m.part]
    if m.kind == "rest":
        return "rest kept"
    if all(i in cue_bars for i in m.part):
        _paste_header(score, part, sb[0], pb[0], canvas)
        return "cue: score's rests kept"
    if len({(b.page, b.system) for b in sb}) > 1 or len({(b.page, b.system) for b in pb}) > 1:
        return "spans lines: skipped"

    t0, t1 = sb[0], sb[-1]
    tst = score.staff(t0)
    space = _space(score, t0)
    il = tst.interline
    pst = part.staff(pb[0])

    pieces = []
    p_x0, p_x1 = pb[0].x0, pb[-1].x1
    if t0.line_start:
        tx0 = tst.left + 0.3 * il  # keep the system's left line
        if pb[0].line_start:
            p_x0 = pst.left
        else:  # borrow the clef/key from the start of the part's line
            hst, h0, h1 = _part_header(part, pb[0])
            pieces.append(_strip(part, hst, pb[0].page, h0, h1, space, il))
    else:
        tx0 = t0.x0
        if pb[0].line_start:  # drop the part's clef/key: mid-line in the score
            p_x0 = pst.header_stop or pst.left + 3 * pst.interline
    if t0.page not in canvas:
        canvas[t0.page] = score.image(t0.page).copy()

    cuts = None
    if len(pb) == 1 and len(sb) > 1 and fps is not None and fpp is not None:
        cuts = _split(score, part, fps, fpp, sb, pb[0], p_x0, p_x1)
    if cuts:
        # paste each piece into its own score bar, so the part's barline
        # lands on the score's
        bounds = [p_x0] + cuts + [p_x1]
        for i, b in enumerate(sb):
            seg = [_strip(part, pst, pb[0].page, bounds[i], bounds[i + 1], space, il)]
            if i == 0 and pieces:
                seg = pieces + seg
            strip = np.hstack(seg) if len(seg) > 1 else seg[0]
            _place(canvas[t0.page], strip, tst, tx0 if i == 0 else b.x0, b.x1, space)
            hw = sum(q.shape[1] for q in seg[:-1])
            _put_rests(canvas[t0.page], score, t0.page, tst, spans, bounds[i], bounds[i + 1],
                       tx0 if i == 0 else b.x0, b.x1, hw, strip.shape[1], pst.interline)
        return "pasted (split)"

    pieces.append(_strip(part, pst, pb[0].page, p_x0, p_x1, space, il))
    strip = np.hstack(pieces) if len(pieces) > 1 else pieces[0]
    _place(canvas[t0.page], strip, tst, tx0, t1.x1, space)
    _put_rests(canvas[t0.page], score, t0.page, tst, spans, p_x0, p_x1, tx0, t1.x1,
               strip.shape[1] - pieces[-1].shape[1], strip.shape[1], pst.interline)
    return "pasted"


def _put_rests(page_img: np.ndarray, score: Document, page: int, tst: Staff, spans: list[tuple[float, float]],
               p_x0: float, p_x1: float, tx0: float, tx1: float, hw: int, w: int, p_il: float) -> None:
    """Where cue notes were erased from the part (spans, part x), put back
    the score's own rests found at the same place in the bar, if the pasted
    part left that spot empty."""
    il = tst.interline
    f = (tx1 - tx0) / max(1, w)  # strip pixels to score pixels
    lo = tx0 + hw * f + PAD  # after a pasted clef and key
    hi = tx1 - PAD
    lines = None
    for a, b in spans:
        a, b = max(a, p_x0), min(b, p_x1)
        if b <= a:
            continue
        sa = tx0 + (hw + (a - p_x0) * il / p_il) * f
        sb = tx0 + (hw + (b - p_x0) * il / p_il) * f
        # rests and the cue's notes needn't stand at quite the same place
        found = score_rests(score, page, tst, lo, hi, sa - 1.5 * il, sb + 1.5 * il)
        if not found:
            continue
        if lines is None:
            ink = (page_img < INK).astype(np.uint8)
            lines = cv2.dilate(_line_mask(page_img.shape, tst, ink), np.ones((5, 1), np.uint8)) > 0
        orig = score.image(page)
        m = max(2, int(0.25 * il))
        for y, x, mask in found:
            hh, ww = mask.shape
            ya, yb, xa, xb = max(0, y - m), y + hh + m, max(0, x - m), x + ww + m
            # the part has something there (a speck left by the erasing doesn't count)
            there = ((page_img[ya:yb, xa:xb] < INK) & ~lines[ya:yb, xa:xb]).astype(np.uint8)
            n, _, st_, _ = cv2.connectedComponentsWithStats(there)
            if any(st_[k, cv2.CC_STAT_AREA] >= 0.1 * il * il for k in range(1, n)):
                continue
            # with the rest's grey rim
            put = np.pad(mask, 1).astype(np.uint8)
            put = cv2.dilate(put, np.ones((3, 3), np.uint8)) > 0
            ya, xa = y - 1, x - 1
            region = page_img[ya:ya + hh + 2, xa:xa + ww + 2]
            src = orig[ya:ya + hh + 2, xa:xa + ww + 2]
            region[put] = np.minimum(region[put], src[put])


def _paste_header(score: Document, part: Document, t0: Bar, p0: Bar, canvas: dict[int, np.ndarray]) -> None:
    """At a line start, put the part's clef and key over the score's (the
    bar itself is kept)."""
    if not t0.line_start:
        return
    tst = score.staff(t0)
    il = tst.interline
    if not tst.header_stop:
        return
    if t0.page not in canvas:
        canvas[t0.page] = score.image(t0.page).copy()
    hst, h0, _ = _part_header(part, p0)
    h1 = header_end(part.image(p0.page), hst, hst.right)
    space = _space(score, t0)
    strip = _strip(part, hst, p0.page, h0, h1, space, il)
    tx0 = tst.left + 0.3 * il
    tx1 = header_end(score.image(t0.page), tst, t0.x1)
    # white up to the end of the score's own clef, key and time, so none of
    # it shows; a wider one (more accidentals) runs into the bar's empty start
    pad = int(tx1 - tx0) - strip.shape[1]
    if pad > 0:
        strip = np.hstack([strip, np.full((strip.shape[0], pad), 255, strip.dtype)])
    _place(canvas[t0.page], strip, tst, tx0, tx0 + strip.shape[1], space)


def compose(score: Document, part: Document, al: Alignment,
            cues: Cues | None = None) -> tuple[dict[int, np.ndarray], list[str]]:
    """cues: from remove_cues: bars that are all cue notes keep the score's
    bar; where cue notes were erased, the score's rests are put in."""
    canvas: dict[int, np.ndarray] = {}
    fps, fpp = Fingerprinter(score), Fingerprinter(part)
    actions = [compose_match(score, part, al, m, canvas, fps, fpp, cues) for m in al.matches]
    for p in score.pages:
        canvas.setdefault(p.number, score.image(p.number))
    return canvas, actions
