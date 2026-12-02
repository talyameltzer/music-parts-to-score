"""Stage 4: a single self-contained HTML page for checking a part by eye.

For every line (system) of the scan: the scanned line, with suspect bars
boxed, and directly under it the recognised music for the same bars as
engraved by Verovio. Red = bar length doesn't match the time signature,
orange = a note the instrument can't play. A toggle hides the lines with
no detected problems.

Layout comes from the Audiveris project (.omr): staff-line positions and
per-bar x ranges for each system. If Audiveris's count of lines on a page
disagrees with the MusicXML's line breaks, that page falls back to showing
the whole page next to all of its bars.
"""

from __future__ import annotations

import base64
import html
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import verovio


@dataclass
class OmrSystem:
    top: float  # y of the top staff line
    bottom: float  # y of the bottom staff line
    left: float
    right: float
    bars: list[tuple[float, float]]  # x range of each bar
    interline: float


def read_omr_layout(omr: Path) -> dict[int, list[OmrSystem]]:
    """Systems per page (1-based) from the Audiveris project."""
    pages: dict[int, list[OmrSystem]] = {}
    with zipfile.ZipFile(omr) as z:
        book = ET.fromstring(z.read("book.xml"))
        for sheet in book.findall("sheet"):
            n = int(sheet.get("number"))
            root = ET.fromstring(z.read(f"sheet#{n}/sheet#{n}.xml"))
            il = float(root.find(".//interline").get("main"))
            systems = []
            for s in root.iter("system"):
                ys, xs = [], []
                for line in s.iter("line"):
                    pts = line.findall("point")
                    ys += [float(p.get("y")) for p in pts]
                    xs += [float(p.get("x")) for p in pts]
                if not ys:
                    continue
                bars = [(float(k.get("left")), float(k.get("right"))) for k in s.findall("stack")]
                systems.append(OmrSystem(min(ys), max(ys), min(xs), max(xs), bars, il))
            pages[n] = systems
    return pages


def _crop(page_img: np.ndarray, systems: list[OmrSystem], k: int) -> tuple[np.ndarray, int]:
    """Crop system k with room for notes above/below, stopping halfway to its neighbours."""
    s = systems[k]
    pad = 5 * s.interline
    top = s.top - pad
    bot = s.bottom + pad
    if k > 0:
        top = max(top, (systems[k - 1].bottom + s.top) / 2)
    if k + 1 < len(systems):
        bot = min(bot, (s.bottom + systems[k + 1].top) / 2)
    y0, y1 = max(0, int(top)), min(page_img.shape[0], int(bot))
    return page_img[y0:y1], y0


def _jpeg_data_uri(img: np.ndarray, width: int = 1400) -> str:
    if img.shape[1] > width:
        img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _mark_bars(img: np.ndarray, y0: int, s: OmrSystem, marks: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Draw translucent boxes over the bars in `marks` (index within system -> BGR)."""
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay = out.copy()
    t, b = int(s.top - 3 * s.interline - y0), int(s.bottom + 3 * s.interline - y0)
    for idx, color in marks.items():
        x0, x1 = s.bars[idx]
        cv2.rectangle(overlay, (int(x0) + 3, max(0, t)), (int(x1) - 3, min(out.shape[0] - 1, b)), color, -1)
    out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
    for idx, color in marks.items():
        x0, x1 = s.bars[idx]
        cv2.rectangle(out, (int(x0) + 3, max(0, t)), (int(x1) - 3, min(out.shape[0] - 1, b)), color, 3)
    return out


class Renderer:
    def __init__(self, musicxml: Path):
        try:
            verovio.enableLog(verovio.LOG_OFF)
        except Exception:
            pass
        self.tk = verovio.toolkit()
        self.tk.setOptions({
            "pageWidth": 2400, "scale": 32, "adjustPageHeight": True, "breaks": "none",
            "pageMarginTop": 10, "pageMarginBottom": 10, "pageMarginLeft": 20, "pageMarginRight": 20,
            "header": "none", "footer": "none",
        })
        if not self.tk.loadData(musicxml.read_text()):
            raise RuntimeError(f"Verovio could not read {musicxml}")

    def bars(self, first: int, last: int) -> str:
        self.tk.select({"measureRange": f"{first}-{last}"})
        self.tk.redoLayout()
        return self.tk.renderToSVG(1)


RED = (0, 0, 212)  # BGR
ORANGE = (0, 112, 224)


def build_review(
    musicxml: Path, report_json: Path, omr: Path, pages_dir: Path, out_html: Path, title: str,
) -> Path:
    report = json.loads(report_json.read_text())
    bars = report["bars"]
    omr_pages = read_omr_layout(omr)
    renderer = Renderer(musicxml)

    # group bars by page, then by system
    by_page: dict[int, dict[int, list[dict]]] = {}
    for b in bars:
        by_page.setdefault(b["page"], {}).setdefault(b["system"], []).append(b)

    blocks = []
    for page in sorted(by_page):
        img = cv2.imread(str(pages_dir / f"p{page:02d}.png"), cv2.IMREAD_GRAYSCALE)
        systems = omr_pages.get(page, [])
        mx_systems = [by_page[page][k] for k in sorted(by_page[page])]
        if len(systems) == len(mx_systems):
            for k, (s, sb) in enumerate(zip(systems, mx_systems)):
                crop, y0 = _crop(img, systems, k)
                marks = {}
                if len(s.bars) == len(sb):  # can box individual bars
                    for i, b in enumerate(sb):
                        if b["out_of_range"]:
                            marks[i] = ORANGE
                        elif b["flagged"]:
                            marks[i] = RED
                scan = _mark_bars(crop, y0, s, marks) if marks else crop
                blocks.append(_block(page, k + 1, sb, scan, renderer))
        else:
            all_bars = [b for sb in mx_systems for b in sb]
            note = (
                f"Audiveris found {len(systems)} lines on this page but marked "
                f"{len(mx_systems)} line breaks, so the page is shown whole."
            )
            blocks.append(_block(page, None, all_bars, img, renderer, note=note))

    n = len(bars)
    n_flag = sum(b["flagged"] for b in bars)
    n_range = sum(b["out_of_range"] for b in bars)
    summary = (
        f"{n} bars · <b>{n - n_flag}</b> pass the duration check ({(n - n_flag) / n:.0%}) · "
        f"<span class='red'>{n_flag} bars with wrong length</span> · "
        f"<span class='orange'>{n_range} notes out of range</span> · "
        f"{report['clefs_fixed']} clefs corrected, {report['clefs_missed']} missed clefs inferred, "
        f"{report['keys_removed']} spurious key changes removed"
    )
    out_html.write_text(PAGE.format(title=html.escape(title), summary=summary, blocks="\n".join(blocks)))
    return out_html


def _block(page, system, sb, scan, renderer, note=""):
    first, last = sb[0]["number"], sb[-1]["number"]
    problems = [b for b in sb if b["flagged"] or b["out_of_range"]]
    items = []
    for b in problems:
        bits = []
        if b["flagged"]:
            bits.append(f"{b['actual']} beats in a bar of {b['expected']}")
        if b["out_of_range"]:
            bits.append(f"{b['out_of_range']} note(s) out of range")
        items.append(f"<li><b>bar {b['number']}</b>: {', '.join(bits)}</li>")
    where = f"Page {page}, line {system}" if system else f"Page {page}"
    return f"""
<section class="sys{' bad' if problems else ''}">
  <h2>{where} <span class="bars">bars {first}–{last}</span></h2>
  {f'<p class="note">{html.escape(note)}</p>' if note else ''}
  <img class="scan" src="{_jpeg_data_uri(scan)}" alt="scan">
  <div class="render">{renderer.bars(first, last)}</div>
  {f'<ul>{"".join(items)}</ul>' if items else '<p class="ok">no problems detected</p>'}
</section>"""


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font: 15px/1.45 -apple-system, system-ui, sans-serif; margin: 0; background: #f4f4f2; color: #222; }}
  header {{ position: sticky; top: 0; background: #fff; border-bottom: 1px solid #ddd; padding: 12px 24px; z-index: 1; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  .red {{ color: #c00000; }} .orange {{ color: #d06000; }}
  label {{ display: inline-block; margin-top: 6px; cursor: pointer; }}
  main {{ max-width: 1450px; margin: 0 auto; padding: 16px 24px 60px; }}
  section {{ background: #fff; border: 1px solid #ddd; border-radius: 6px; margin: 0 0 18px; padding: 10px 16px 12px; }}
  section.bad {{ border-left: 4px solid #c00000; }}
  h2 {{ font-size: 15px; margin: 0 0 6px; }}
  .bars {{ color: #777; font-weight: normal; margin-left: 8px; }}
  .scan {{ width: 100%; display: block; border: 1px solid #eee; }}
  .render svg {{ width: 100%; height: auto; display: block; margin-top: 6px; }}
  ul {{ margin: 6px 0 0; padding-left: 20px; font-size: 14px; }}
  .ok {{ color: #2a7a2a; margin: 6px 0 0; font-size: 14px; }}
  .note {{ color: #a05000; margin: 0 0 6px; font-size: 14px; }}
  body.only-bad section:not(.bad) {{ display: none; }}
</style></head>
<body>
<header>
  <h1>{title}</h1>
  <div>{summary}</div>
  <label><input type="checkbox" id="onlybad"> Show only lines with problems</label>
  <div style="font-size:13px;color:#666;margin-top:4px">
    Each line: the scan (problem bars boxed), then the recognised music below it.
    Bar-length and range checks catch rhythm and octave errors, not wrong pitches; compare the two by eye.
  </div>
</header>
<main>
{blocks}
</main>
<script>
  document.getElementById('onlybad').addEventListener('change', e =>
    document.body.classList.toggle('only-bad', e.target.checked));
</script>
</body></html>
"""
