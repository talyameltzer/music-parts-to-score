"""A score or part PDF with its prepared pages and detected layout (cached)."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from . import barlines as B
from .detect import detect_page, header_stops, smooth_header_stops
from .layout import Bar, Page, Staff, System, staff_sequence
from .prepare import prepare

import hashlib

# The layout cache is reused only if the detection code is unchanged: a hash
# of the modules that produce it (a hand-kept version number was forgotten).
_HERE = Path(__file__).parent
LAYOUT_VERSION = hashlib.sha256(b"".join(
    (_HERE / m).read_bytes() for m in ("detect.py", "barlines.py", "layout.py", "prepare.py", "document.py")
)).hexdigest()[:16]


class Document:
    def __init__(self, pdf: Path, workdir: Path, staves_per_system: int | None = None):
        self.pdf = Path(pdf)
        self.workdir = Path(workdir)
        self._n = staves_per_system
        self.warnings: list[str] = []

    # ---------------------------------------------------------- pages
    @property
    def pages_dir(self) -> Path:
        return self.workdir / "pages"

    def ensure_pages(self) -> None:
        stamp = self.workdir / "pages.source"
        src = f"{self.pdf.resolve()}:{self.pdf.stat().st_mtime_ns}"
        if not (stamp.exists() and stamp.read_text() == src):
            print(f"preparing pages of {self.pdf.name}")
            prepare(self.pdf, self.workdir)
            stamp.write_text(src)

    def image(self, page: int) -> np.ndarray:
        return self._images[page]

    @cached_property
    def _images(self) -> dict[int, np.ndarray]:
        self.ensure_pages()
        files = sorted(self.pages_dir.glob("p*.png"))
        return {i: cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for i, f in enumerate(files, start=1)}

    # ---------------------------------------------------------- layout
    @cached_property
    def pages(self) -> list[Page]:
        cache = self.workdir / "layout.json"
        self.ensure_pages()
        src = (self.workdir / "pages.source").read_text()
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("version") == LAYOUT_VERSION and data.get("source") == src and data.get("n") == self._n:
                self.warnings = data["warnings"]
                return [_page_from_json(p) for p in data["pages"]]
        pages = [detect_page(img, n) for n, img in self._images.items()]
        n = self._n or B.common_staff_count(pages)
        pages, self.warnings = B.regroup_systems(pages, n)
        pages = B.filter_by_image(pages, self._images) if n == 1 else B.filter_by_system(pages, self._images)
        for p in pages:
            header_stops(self._images[p.number], p)
        smooth_header_stops(pages)
        cache.write_text(json.dumps({
            "version": LAYOUT_VERSION, "source": src, "n": self._n,
            "warnings": self.warnings, "pages": [asdict(p) for p in pages],
        }))
        return pages

    @property
    def staves_per_system(self) -> int:
        return B.common_staff_count(self.pages)

    def bars(self, staff_idx: int) -> list[Bar]:
        return staff_sequence(self.pages, staff_idx)

    def staff(self, bar: Bar) -> Staff:
        return self.page(bar.page).systems[bar.system].staves[bar.staff]

    def page(self, number: int) -> Page:
        return self.pages[number - 1]


def _page_from_json(d: dict) -> Page:
    systems = []
    for s in d["systems"]:
        staves = []
        for st in s["staves"]:
            st = dict(st)
            st["lines"] = [[tuple(p) for p in line] for line in st["lines"]]
            st["barlines"] = [tuple(b) for b in st["barlines"]]
            staves.append(Staff(**st))
        systems.append(System(staves))
    return Page(d["number"], systems)
