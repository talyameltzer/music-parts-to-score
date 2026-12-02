"""Page layout: systems, staves and bars, independent of how they were found.

The rest of scoreswap only uses these dataclasses. Today they are filled from
an Audiveris project (see `audiveris.py`); another detector can fill them too.
All coordinates are pixels of the prepared page images (work/<doc>/pages).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Staff:
    lines: list[list[tuple[float, float]]]  # 5 staff lines, each a polyline of (x, y)
    left: float
    right: float
    interline: float
    barlines: list[tuple[float, float]] = field(default_factory=list)  # (x_left, x_right) of each barline
    header_stop: float | None = None  # end of the line-start clef/key area, if known

    def y_top(self, x: float) -> float:
        return _interp(self.lines[0], x)

    def y_bottom(self, x: float) -> float:
        return _interp(self.lines[-1], x)

    @property
    def top(self) -> float:
        return min(y for _, y in self.lines[0])

    @property
    def bottom(self) -> float:
        return max(y for _, y in self.lines[-1])


@dataclass
class System:
    staves: list[Staff]


@dataclass
class Page:
    number: int  # 1-based
    systems: list[System]


@dataclass
class Bar:
    """One bar on one staff. x0..x1 is the space between the barlines (for a
    line-start bar x0 is the staff's left end, so it includes the clef/key)."""

    page: int
    system: int  # 0-based on the page
    staff: int  # 0-based in the system
    index: int  # 0-based within the line
    x0: float
    x1: float
    line_start: bool


def _interp(polyline: list[tuple[float, float]], x: float) -> float:
    xs = [p[0] for p in polyline]
    ys = [p[1] for p in polyline]
    return float(np.interp(x, xs, ys))


def merge_barlines(barlines: list[tuple[float, float]], interline: float) -> list[tuple[float, float]]:
    """Group barlines closer than ~1.5 interline (double, final and repeat
    barlines) into one boundary spanning the group."""
    groups: list[list[float]] = []
    for x0, x1 in sorted(barlines):
        if groups and x0 - groups[-1][1] < 1.5 * interline:
            groups[-1][1] = max(groups[-1][1], x1)
        else:
            groups.append([x0, x1])
    return [(a, b) for a, b in groups]


def bars_of_staff(page: int, system: int, staff_idx: int, staff: Staff) -> list[Bar]:
    il = staff.interline
    bounds = merge_barlines(staff.barlines, il)
    # a barline at the very start of the line (system bracket) isn't a bar boundary
    if bounds and bounds[0][0] - staff.left < 1.0 * il:
        bounds = bounds[1:]
    edges = [(staff.left, staff.left)] + bounds
    if staff.right - edges[-1][1] > 2.0 * il:  # line doesn't end with a barline
        edges.append((staff.right, staff.right))
    bars = []
    for i, ((_, a), (b, _)) in enumerate(zip(edges, edges[1:])):
        if b - a < 2.5 * il:  # double barline or repeat sign, not a bar
            continue
        bars.append(Bar(page, system, staff_idx, len(bars), a, b, line_start=not bars))
    return bars


def staff_sequence(pages: list[Page], staff_idx: int) -> list[Bar]:
    """All bars of one staff position (e.g. the 3rd staff of every system), in reading order."""
    out = []
    for p in pages:
        for si, s in enumerate(p.systems):
            if staff_idx < len(s.staves):
                out += bars_of_staff(p.number, si, staff_idx, s.staves[staff_idx])
    return out
