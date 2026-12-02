"""Paste the part's bars over the matching staff of the score.

Each part bar (or group of bars, for 2:1 / 1:2 matches) is warped so that its
five staff lines land exactly on the score staff's lines, and stretched to the
score bar's width. Content above and below the staff (ledger-line notes,
dynamics, slurs) comes along up to halfway to the neighbouring staves.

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
from .match import Alignment, Match

PAD = 2  # pixels kept clear next to the score's barlines


@dataclass
class Space:
    """Interlines available above the top line / below the bottom line."""
    up: float
    down: float


def _space(score: Document, bar: Bar) -> Space:
    """Half the gap to the neighbouring staves (or 5 interlines at a system edge)."""
    sys = score.page(bar.page).systems[bar.system]
    st = sys.staves[bar.staff]
    il = st.interline
    xm = (bar.x0 + bar.x1) / 2
    up = down = 5.0
    if bar.staff > 0:
        up = (st.y_top(xm) - sys.staves[bar.staff - 1].y_bottom(xm)) / il / 2
    if bar.staff + 1 < len(sys.staves):
        down = (sys.staves[bar.staff + 1].y_top(xm) - st.y_bottom(xm)) / il / 2
    return Space(min(up, 6.0), min(down, 6.0))


def _strip(doc: Document, st: Staff, page: int, x0: float, x1: float, space: Space, il_out: float) -> np.ndarray:
    """Part region x0..x1 warped into a horizontal strip with straight staff
    lines at interline il_out, top line at y = space.up * il_out."""
    il = st.interline
    scale = il_out / il
    w_out = max(1, int(round((x1 - x0) * scale)))
    h_out = int(round((space.up + 4 + space.down) * il_out))
    src = np.float32([[x0, st.y_top(x0)], [x1, st.y_top(x1)], [x0, st.y_bottom(x0)]])
    top = space.up * il_out
    dst = np.float32([[0, top], [w_out, top], [0, top + 4 * il_out]])
    m = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(
        doc.image(page), m, (w_out, h_out), flags=cv2.INTER_AREA, borderValue=255,
    )


def _place(canvas: np.ndarray, strip: np.ndarray, st: Staff, tx0: float, tx1: float, space: Space) -> None:
    """Warp the strip onto the score: its staff lines onto st's, x range tx0..tx1."""
    il = st.interline
    h, w = strip.shape
    top = space.up * il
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
    canvas[ya:yb, xa:xb] = warped[ya:yb, xa:xb]


def _part_header(part: Document, bar: Bar) -> tuple[Staff, float, float]:
    st = part.staff(bar)
    return st, st.left, st.header_stop or st.left + 3 * st.interline


def compose_match(score: Document, part: Document, al: Alignment, m: Match, canvas: dict[int, np.ndarray]) -> str:
    """Paste one match into the score page canvases. Returns what was done."""
    if not m.part or not m.score:
        return "unmatched"
    sb = [al.score_bars[j] for j in m.score]
    pb = [al.part_bars[i] for i in m.part]
    if m.kind == "rest":
        return "rest kept"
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
    pieces.append(_strip(part, pst, pb[0].page, p_x0, p_x1, space, il))

    strip = np.hstack(pieces) if len(pieces) > 1 else pieces[0]
    if t0.page not in canvas:
        canvas[t0.page] = score.image(t0.page).copy()
    _place(canvas[t0.page], strip, tst, tx0, t1.x1, space)
    return "pasted"


def compose(score: Document, part: Document, al: Alignment) -> tuple[dict[int, np.ndarray], list[str]]:
    canvas: dict[int, np.ndarray] = {}
    actions = [compose_match(score, part, al, m, canvas) for m in al.matches]
    for p in score.pages:
        canvas.setdefault(p.number, score.image(p.number))
    return canvas, actions
