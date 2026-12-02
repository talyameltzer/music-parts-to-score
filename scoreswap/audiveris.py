"""Layout detection with Audiveris (https://github.com/Audiveris/audiveris).

Only Audiveris's early steps are run (staff lines, barlines, systems and
line-start headers), which are fast and reliable on printed music; no
symbol recognition is needed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

from .layout import Page, Staff, System

DEFAULT_PATHS = [
    "/Applications/Audiveris.app/Contents/MacOS/Audiveris",  # macOS installer
    "/opt/audiveris/bin/Audiveris",  # Linux .deb
    r"C:\Program Files\Audiveris\Audiveris.exe",  # Windows
]

# prepared pages are written at this resolution (see prepare.py)
CONSTANTS = [
    "org.audiveris.omr.image.ImageLoading.pdfResolution=300",
    # scans are rarely perfectly straight; don't mistake that for an indented system
    "org.audiveris.omr.sheet.SystemManager.minIndentation=5",
]


def find_audiveris() -> str:
    exe = os.environ.get("AUDIVERIS") or shutil.which("audiveris") or shutil.which("Audiveris")
    if exe:
        return exe
    for p in DEFAULT_PATHS:
        if Path(p).exists():
            return p
    raise FileNotFoundError(
        "Audiveris not found. Install it from https://github.com/Audiveris/audiveris/releases "
        "or set the AUDIVERIS environment variable to its executable."
    )


def run_layout(clean_pdf: Path, out_dir: Path, log: Path | None = None) -> Path:
    """Run Audiveris up to the HEADERS step; return the .omr project path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [find_audiveris(), "-batch", "-save", "-step", "HEADERS"]
    for c in CONSTANTS:
        cmd += ["-constant", c]
    cmd += ["-output", str(out_dir), "--", str(clean_pdf)]
    with open(log or out_dir / "audiveris.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    omr = out_dir / (clean_pdf.stem + ".omr")
    if not omr.exists():
        raise RuntimeError(f"Audiveris produced no project; see {log or out_dir / 'audiveris.log'}")
    return omr


def read_layout(omr: Path) -> list[Page]:
    pages = []
    with zipfile.ZipFile(omr) as z:
        book = ET.fromstring(z.read("book.xml"))
        for sheet in book.findall("sheet"):
            n = int(sheet.get("number"))
            name = f"sheet#{n}/sheet#{n}.xml"
            if name not in z.namelist():  # page Audiveris rejected (e.g. a title page)
                pages.append(Page(n, []))
                continue
            pages.append(Page(n, _read_sheet(ET.fromstring(z.read(name)))))
    return pages


def _read_sheet(root: ET.Element) -> list[System]:
    il_el = root.find(".//interline")
    if il_el is None:
        return []
    interline = float(il_el.get("main"))
    systems = []
    for s in root.iter("system"):
        inters = {e.get("id"): e for e in s.iter() if e.get("id")}
        staves = []
        for st in s.iter("staff"):
            if st.find("lines") is None:
                continue
            lines = [
                [(float(p.get("x")), float(p.get("y"))) for p in line.findall("point")]
                for line in st.find("lines").findall("line")
            ]
            if len(lines) != 5:  # tablature, percussion one-liners etc. not supported
                continue
            barlines = []
            for bid in (st.findtext("barlines") or "").split():
                b = inters.get(bid)
                bounds = b.find("bounds") if b is not None else None
                if bounds is not None:
                    x, w = float(bounds.get("x")), float(bounds.get("w"))
                    barlines.append((x, x + w))
            header = st.find("header")
            stop = float(header.get("stop")) if header is not None and header.get("stop") else None
            staves.append(Staff(
                lines=lines, left=float(st.get("left")), right=float(st.get("right")),
                interline=interline, barlines=barlines, header_stop=stop,
            ))
        if staves:
            systems.append(System(staves))
    return systems
