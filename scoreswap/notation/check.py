"""Stage 3: automatic sanity checks on recognised MusicXML.

The main check: every bar's notated duration must equal its time signature
(pickup bars at the start of a movement and the final bar are allowed to be
short). Wrong rhythms, missed dots, missed tuplets and missed meter changes
all show up here. Pitches cannot be checked this way - that's what the
visual review page is for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import music21 as m21


@dataclass
class BarIssue:
    measure: str  # measure number as printed in the MusicXML
    index: int  # 0-based position in the part
    expected: Fraction  # quarter lengths
    actual: Fraction
    kind: str  # "short", "long", "no-time-signature"

    def describe(self) -> str:
        if self.kind == "no-time-signature":
            return f"bar {self.measure}: no time signature in effect"
        diff = self.actual - self.expected
        word = "too long" if diff > 0 else "too short"
        return (
            f"bar {self.measure}: {_ql(self.actual)} beats in a bar of "
            f"{_ql(self.expected)} ({word} by {_ql(abs(diff))})"
        )


@dataclass
class PartReport:
    path: Path
    n_measures: int = 0
    n_notes: int = 0
    time_signatures: list[tuple[str, str]] = field(default_factory=list)  # (bar, "3/4")
    keys: list[tuple[str, str]] = field(default_factory=list)
    clefs: list[tuple[str, str]] = field(default_factory=list)
    issues: list[BarIssue] = field(default_factory=list)

    @property
    def ok_ratio(self) -> float:
        return 1 - len(self.issues) / self.n_measures if self.n_measures else 0.0

    def summary(self) -> str:
        lines = [
            f"{self.path.name}: {self.n_measures} bars, {self.n_notes} notes, "
            f"{self.n_measures - len(self.issues)}/{self.n_measures} bars "
            f"pass the duration check ({self.ok_ratio:.0%})",
            "  time signatures: " + ", ".join(f"{ts}@{b}" for b, ts in self.time_signatures),
            "  keys: " + ", ".join(f"{k}@{b}" for b, k in self.keys),
            "  clefs: " + ", ".join(f"{c}@{b}" for b, c in self.clefs),
        ]
        lines += ["  " + i.describe() for i in self.issues]
        return "\n".join(lines)


def _ql(x: Fraction) -> str:
    """Quarter lengths as a readable number of quarter-note beats."""
    x = Fraction(x).limit_denominator(64)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def check_part(part: m21.stream.Part, path: Path) -> PartReport:
    rep = PartReport(path=path)
    measures = list(part.getElementsByClass(m21.stream.Measure))
    rep.n_measures = len(measures)
    current_ts: m21.meter.TimeSignature | None = None

    for idx, m in enumerate(measures):
        num = str(m.measureNumberWithSuffix() if hasattr(m, "measureNumberWithSuffix") else m.number)
        for ts in m.getElementsByClass(m21.meter.TimeSignature):
            current_ts = ts
            rep.time_signatures.append((num, ts.ratioString))
        for k in m.getElementsByClass(m21.key.KeySignature):
            rep.keys.append((num, f"{k.sharps:+d}"))
        for c in m.getElementsByClass(m21.clef.Clef):
            rep.clefs.append((num, c.sign + str(c.line or "")))
        rep.n_notes += len(m.recurse().notes)

        if current_ts is None:
            rep.issues.append(BarIssue(num, idx, Fraction(0), Fraction(0), "no-time-signature"))
            continue
        expected = Fraction(current_ts.barDuration.quarterLength).limit_denominator(64)
        # with several voices, a bar is as long as its longest voice
        voices = list(m.voices) or [m]
        actual = max(
            Fraction(v.duration.quarterLength).limit_denominator(64)
            if v is not m
            else Fraction(m.duration.quarterLength).limit_denominator(64)
            for v in voices
        )
        if actual == expected:
            continue
        # pickup bar (first bar, or first bar after a double/final barline) or last bar
        is_edge = idx == 0 or idx == len(measures) - 1 or _follows_section_end(measures, idx)
        if actual < expected and is_edge:
            continue
        rep.issues.append(
            BarIssue(num, idx, expected, actual, "long" if actual > expected else "short")
        )
    return rep


def _follows_section_end(measures: list[m21.stream.Measure], idx: int) -> bool:
    prev = measures[idx - 1]
    bl = prev.rightBarline
    return bl is not None and bl.type in ("final", "light-heavy", "double", "light-light")


def check_file(path: Path) -> list[PartReport]:
    score = m21.converter.parse(str(path))
    return [check_part(p, path) for p in score.parts]


if __name__ == "__main__":
    import sys

    for f in sys.argv[1:]:
        for r in check_file(Path(f)):
            print(r.summary())
