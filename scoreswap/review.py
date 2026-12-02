"""A self-contained HTML page for checking the result.

Top: the matches the program is unsure about (unmatched bars, poor fits),
each shown as score bar (before), part bar(s) used, and score bar (after).
Below: every page, original and new side by side.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import cv2
import numpy as np

from .document import Document
from .layout import Bar
from .match import Alignment, Match


def _uri(img: np.ndarray, width: int | None = None, quality: int = 80) -> str:
    if width and img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _crop(img: np.ndarray, doc: Document, bars: list[Bar], margin: float = 4.0) -> np.ndarray:
    a, b = bars[0], bars[-1]
    st = doc.staff(a)
    il = st.interline
    xm = (a.x0 + b.x1) / 2
    y0 = int(max(0, st.y_top(xm) - margin * il))
    y1 = int(min(img.shape[0], st.y_bottom(xm) + margin * il))
    x0 = int(max(0, a.x0 - 0.5 * il))
    x1 = int(min(img.shape[1], b.x1 + 0.5 * il))
    return img[y0:y1, x0:x1]


def _where(b: Bar) -> str:
    return f"p.{b.page} line {b.system + 1} bar {b.index + 1}"


def build_review(
    score: Document, part: Document, al: Alignment, new_pages: dict[int, np.ndarray],
    actions: list[str], ranked: list[Alignment], out: Path, title: str,
) -> Path:
    items = []
    for m, act in zip(al.matches, actions):
        if not (m.doubtful or act.startswith("spans")):
            continue
        sb = [al.score_bars[j] for j in m.score]
        pb = [al.part_bars[i] for i in m.part]
        cells = []
        if sb:
            cells.append(("score before", _crop(score.image(sb[0].page), score, sb)))
        if pb:
            cells.append(("part", _crop(part.image(pb[0].page), part, pb)))
        if sb:
            cells.append(("score after", _crop(new_pages[sb[0].page], score, sb)))
        where = []
        if sb:
            where.append(f"score {_where(sb[0])}" + (f"–{sb[-1].index + 1}" if len(sb) > 1 else ""))
        if pb:
            where.append(f"part {_where(pb[0])}" + (f"–{pb[-1].index + 1}" if len(pb) > 1 else ""))
        why = {
            "skip-part": "part bar not matched to any score bar (not pasted)",
            "skip-score": "score bar with no part bar (left as it was)",
        }.get(m.kind, f"{m.kind} match, weak fit (cost {m.cost:.2f})")
        if act.startswith("spans"):
            why += "; spans two lines, not pasted"
        imgs = "".join(
            f'<figure><img src="{_uri(c, 900)}"><figcaption>{html.escape(t)}</figcaption></figure>'
            for t, c in cells
        )
        items.append(
            f'<section class="item" id="s{sb[0].page if sb else 0}">'
            f'<h3>{html.escape(" · ".join(where))}</h3><p class="why">{html.escape(why)}</p>'
            f'<div class="row">{imgs}</div></section>'
        )

    pages = []
    for p in score.pages:
        n = p.number
        pages.append(
            f'<section class="page"><h3>Page {n}</h3><div class="pair">'
            f'<figure><img loading="lazy" src="{_uri(score.image(n), 1100, 70)}"><figcaption>original</figcaption></figure>'
            f'<figure><img loading="lazy" src="{_uri(new_pages[n], 1100, 70)}"><figcaption>new</figcaption></figure>'
            f"</div></section>"
        )

    n_pasted = sum(a.startswith("pasted") for a in actions)
    staff_line = ", ".join(f"staff {r.staff + 1}: {r.mean_cost:.2f}" for r in ranked)
    summary = (
        f"Part matched to <b>staff {al.staff + 1}</b> of the score (fit per staff, lower is better: {staff_line}). "
        f"{len(al.score_bars)} score bars, {len(al.part_bars)} part bars; {n_pasted} groups pasted, "
        f"{sum(a == 'rest kept' for a in actions)} multi-bar rests left as they were. "
        f"<b>{len(items)}</b> places to check."
    )
    out.write_text(PAGE.format(
        title=html.escape(title), summary=summary,
        items="\n".join(items) or "<p>Nothing doubtful was found.</p>",
        pages="\n".join(pages),
    ))
    return out


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
  body {{ font: 15px/1.45 -apple-system, system-ui, sans-serif; margin: 0; background: #f4f4f2; color: #222; }}
  header {{ background: #fff; border-bottom: 1px solid #ddd; padding: 14px 24px; }}
  h1 {{ font-size: 20px; margin: 0 0 6px; }}
  h2 {{ font-size: 17px; margin: 24px 0 10px; }}
  h3 {{ font-size: 14px; margin: 0 0 4px; }}
  main {{ max-width: 1500px; margin: 0 auto; padding: 8px 24px 60px; }}
  .item, .page {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 10px 14px; margin: 0 0 14px; }}
  .item {{ border-left: 4px solid #d07000; }}
  .why {{ margin: 0 0 8px; color: #8a4b00; font-size: 14px; }}
  .row {{ display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }}
  .row img {{ max-height: 190px; max-width: 100%; border: 1px solid #eee; }}
  .pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .pair img {{ width: 100%; border: 1px solid #eee; }}
  figure {{ margin: 0; }}
  figcaption {{ font-size: 12px; color: #777; }}
</style></head><body>
<header><h1>{title}</h1><div>{summary}</div></header>
<main>
<h2>Places to check</h2>
{items}
<h2>All pages</h2>
{pages}
</main></body></html>
"""
