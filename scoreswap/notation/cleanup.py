"""Stage 3: rule-based clean-up of Audiveris MusicXML for one instrumental part.

Works directly on the MusicXML tree (not via music21) so everything Audiveris
got right is kept untouched. In order:

  1. merge  - Audiveris may split a part into several "movement" files;
              join them into one part with continuous bar numbers.
  2. clefs  - replace clefs the instrument never uses (e.g. a bass clef in a
              clarinet part, or "treble 8vb") and move the notes read under
              the wrong clef back to their real pitch (same staff position).
  3. keys   - a key change is only believed at a section boundary (double or
              final barline, time-signature change, movement start); within a
              section the most frequently read key wins.
  4. spell  - recompute every note's alteration from the corrected key, the
              accidentals in the bar, and ties.
  5. text   - drop OCR text (titles, copyright, lyrics, garbled words).
  6. part   - name the instrument (and set B♭ transposition for clarinet).
  7. check  - bars whose length doesn't match the time signature are coloured
              red, so they stand out in MuseScore, and listed in the report.
"""

from __future__ import annotations

import copy
import json
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET

from .instruments import Instrument

STEPS = "CDEFGAB"
SHARP_ORDER = "FCGDAEB"
FLAT_ORDER = "BEADGCF"
ACCIDENTAL_ALTER = {
    "sharp": 1, "flat": -1, "natural": 0,
    "double-sharp": 2, "sharp-sharp": 2, "flat-flat": -2,
    "natural-sharp": 1, "natural-flat": -1,
}
SECTION_BARLINES = {"light-light", "light-heavy", "heavy-light", "heavy-heavy"}
FLAG_COLOR = "#D40000"  # bar length wrong
RANGE_COLOR = "#E07000"  # note outside the instrument's range

# MusicXML <attributes> child order (schema sequence)
ATTR_ORDER = [
    "footnote", "level", "divisions", "key", "time", "staves", "part-symbol",
    "instruments", "clef", "staff-details", "transpose", "for-part",
    "directive", "measure-style",
]


# ---------------------------------------------------------------- helpers

def diatonic(step: str, octave: int) -> int:
    return octave * 7 + STEPS.index(step)


def clef_bottom_line(clef: tuple[str, int, int]) -> int:
    """Diatonic number of the bottom staff line under a clef (sign, line, octave-change)."""
    sign, line, octch = clef
    ref = {"G": diatonic("G", 4), "F": diatonic("F", 3), "C": diatonic("C", 4)}[sign]
    return ref - 2 * (line - 1) + 7 * octch


def midi(step: str, alter: int, octave: int) -> int:
    return 12 * (octave + 1) + [0, 2, 4, 5, 7, 9, 11][STEPS.index(step)] + alter


AUDIVERIS_DEFAULT_CLEF = ("G", 2, 0)  # what Audiveris assumes when it misses a clef


def system_notes(measures: list[ET.Element], i: int, layout: list[tuple[int, int]]) -> list[int]:
    """Diatonic numbers of the notes from bar i to the end of its system,
    stopping at the first clef element."""
    out = []
    for j in range(i, len(measures)):
        if j > i and layout[j] != layout[i]:
            break
        for el in measures[j]:
            if el.tag == "attributes" and el.find("clef") is not None and j > i:
                return out
            p = el.find("pitch") if el.tag == "note" else None
            if p is not None:
                out.append(diatonic(p.findtext("step"), int(p.findtext("octave"))))
    return out


def out_of_range(notes: list[int], read: tuple, true: tuple, inst: Instrument) -> int:
    """How many notes would fall outside the instrument's range if they had
    been read under clef `read` (their real clef being `true`)."""
    shift = clef_bottom_line(true) - clef_bottom_line(read)
    lo, hi = inst.range
    n = 0
    for d in notes:
        d += shift
        m = midi(STEPS[d % 7], 0, d // 7)
        n += m < lo or m > hi
    return n


def key_alter(fifths: int, step: str) -> int:
    if fifths > 0 and step in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and step in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def read_clef(el: ET.Element) -> tuple[str, int, int]:
    sign = el.findtext("sign", "G")
    line = int(el.findtext("line") or {"G": 2, "F": 4, "C": 3}.get(sign, 2))
    octch = int(el.findtext("clef-octave-change") or 0)
    return (sign, line, octch)


def write_clef(el: ET.Element, clef: tuple[str, int, int]) -> None:
    for child in list(el):
        el.remove(child)
    ET.SubElement(el, "sign").text = clef[0]
    ET.SubElement(el, "line").text = str(clef[1])
    if clef[2]:
        ET.SubElement(el, "clef-octave-change").text = str(clef[2])


def true_clef(read: tuple[str, int, int], inst: Instrument) -> tuple[str, int, int]:
    allowed = [(s, l, 0) for s, l in inst.clefs]
    if read in allowed:
        return read
    same_family = [c for c in allowed if c[0] == read[0]]
    return same_family[0] if same_family else allowed[0]


def insert_in_attributes(attrs: ET.Element, el: ET.Element) -> None:
    """Insert `el` into <attributes> respecting the schema order."""
    rank = ATTR_ORDER.index(el.tag)
    for i, child in enumerate(list(attrs)):
        if child.tag in ATTR_ORDER and ATTR_ORDER.index(child.tag) > rank:
            attrs.insert(i, el)
            return
    attrs.append(el)


def first_attributes(measure: ET.Element) -> ET.Element:
    attrs = measure.find("attributes")
    if attrs is None:
        attrs = ET.Element("attributes")
        # after any leading <print>
        idx = 1 if len(measure) and measure[0].tag == "print" else 0
        measure.insert(idx, attrs)
    return attrs


def load_mxl(path: Path) -> ET.Element:
    if path.suffix == ".mxl":
        with zipfile.ZipFile(path) as z:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            rootfile = container.find(".//rootfile").get("full-path")
            return ET.fromstring(z.read(rootfile))
    return ET.parse(path).getroot()


# ---------------------------------------------------------------- report

@dataclass
class BarInfo:
    number: int
    page: int  # 1-based page of the part
    system: int  # 1-based system on that page
    expected: str = ""  # bar length in quarter notes, e.g. "4" or "3/2"
    actual: str = ""
    flagged: bool = False  # bar length doesn't match the time signature
    out_of_range: int = 0  # notes the instrument can't play


@dataclass
class CleanupReport:
    instrument: str
    bars: list[BarInfo] = field(default_factory=list)
    clefs_fixed: int = 0
    clefs_missed: int = 0  # system starts where Audiveris silently fell back to treble
    notes_moved: int = 0  # notes re-pitched after a clef fix
    keys_removed: int = 0
    keys: list[tuple[int, int]] = field(default_factory=list)  # (bar, fifths) as written
    alters_changed: int = 0
    texts_removed: int = 0

    @property
    def flagged(self) -> list[BarInfo]:
        return [b for b in self.bars if b.flagged]

    def summary(self) -> str:
        n, f = len(self.bars), len(self.flagged)
        return (
            f"{self.instrument}: {n} bars, {n - f}/{n} pass the duration check "
            f"({(n - f) / n:.0%})\n"
            f"  clefs corrected: {self.clefs_fixed}, missed clefs inferred: {self.clefs_missed} "
            f"(notes re-pitched: {self.notes_moved})\n"
            f"  notes outside the instrument's range: {sum(b.out_of_range for b in self.bars)}\n"
            f"  spurious key changes removed: {self.keys_removed}; keys kept: "
            + ", ".join(f"{k:+d}@{b}" for b, k in self.keys) + "\n"
            f"  note spellings changed by key/accidental recomputation: {self.alters_changed}\n"
            f"  OCR text items removed: {self.texts_removed}"
        )


def _ql(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


# ---------------------------------------------------------------- stages

def merge(
    roots: list[ET.Element], file_starts_page: list[bool] | None = None,
) -> tuple[ET.Element, list[tuple[int, int]]]:
    """Join the first part of every file into the first file's tree.
    `file_starts_page[k]` says whether file k begins at the top of a page
    (Audiveris doesn't mark that inside the file).
    Returns the tree and, per bar, its (page, system-on-page)."""
    file_starts: dict[int, bool] = {}  # first bar index -> starts a page
    count = 0
    for k, r in enumerate(roots[:-1], start=1):
        count += len(r.find("part").findall("measure"))
        file_starts[count] = bool(file_starts_page and file_starts_page[k])

    base = roots[0]
    part = base.find("part")
    for extra in roots[1:]:
        for m in extra.find("part").findall("measure"):
            part.append(m)

    layout: list[tuple[int, int]] = []
    page, system = 1, 0
    for i, m in enumerate(part.findall("measure")):
        pr = m.find("print")
        new_page = (pr is not None and pr.get("new-page") == "yes") or file_starts.get(i, False)
        new_sys = pr is not None and pr.get("new-system") == "yes"
        if i == 0:
            system = 1
        elif new_page:
            page, system = page + 1, 1
        elif new_sys or i in file_starts:
            system += 1
        layout.append((page, system))
        m.set("number", str(i + 1))
        m.attrib.pop("implicit", None)
    return base, layout


def section_starts(measures: list[ET.Element]) -> set[int]:
    starts = {0}
    for i, m in enumerate(measures):
        for bl in m.findall("barline"):
            if bl.get("location", "right") == "right" and bl.findtext("bar-style") in SECTION_BARLINES:
                starts.add(i + 1)
        if i and m.find("attributes/time") is not None:
            starts.add(i)
    return {s for s in starts if s < len(measures)}


def decide_keys(measures: list[ET.Element]) -> list[int]:
    """True key (fifths) for every bar."""
    starts = sorted(section_starts(measures)) + [len(measures)]
    keys = [0] * len(measures)
    current = 0
    for a, b in zip(starts, starts[1:]):
        reads = [
            int(k.findtext("fifths", "0"))
            for m in measures[a:b]
            for k in m.findall("attributes/key")
        ]
        if reads:
            current = Counter(reads).most_common(1)[0][0]
        for i in range(a, b):
            keys[i] = current
    return keys


def clean_text(root: ET.Element, rep: CleanupReport) -> None:
    for tag in ("credit", "movement-title", "movement-number", "work"):
        for el in root.findall(tag):
            root.remove(el)
            rep.texts_removed += 1
    ident = root.find("identification")
    if ident is not None:
        for tag in ("creator", "rights"):
            for el in ident.findall(tag):
                ident.remove(el)
                rep.texts_removed += 1
    for m in root.iter("measure"):
        for note in m.findall("note"):
            for ly in note.findall("lyric"):
                note.remove(ly)
                rep.texts_removed += 1
        for d in m.findall("direction"):
            for dt in d.findall("direction-type"):
                if dt.find("words") is not None and all(c.tag == "words" for c in dt):
                    d.remove(dt)
                    rep.texts_removed += 1
            if d.find("direction-type") is None:
                m.remove(d)


def set_instrument(root: ET.Element, inst: Instrument) -> None:
    sp = root.find("part-list/score-part")
    for tag in ("part-name", "part-abbreviation"):
        el = sp.find(tag)
        if el is None:
            el = ET.SubElement(sp, tag)
        el.text = inst.name if tag == "part-name" else inst.abbreviation
    si = sp.find("score-instrument")
    if si is not None:
        for child in list(si):
            si.remove(child)
        ET.SubElement(si, "instrument-name").text = inst.name
        ET.SubElement(si, "instrument-sound").text = inst.sound
    mi = sp.find("midi-instrument")
    if mi is not None:
        prog = mi.find("midi-program")
        if prog is None:
            prog = ET.SubElement(mi, "midi-program")
        prog.text = str(inst.midi_program)
    if inst.transpose:
        attrs = first_attributes(root.find("part/measure"))
        for t in attrs.findall("transpose"):
            attrs.remove(t)
        t = ET.Element("transpose")
        ET.SubElement(t, "diatonic").text = str(inst.transpose[0])
        ET.SubElement(t, "chromatic").text = str(inst.transpose[1])
        insert_in_attributes(attrs, t)


def fix_measures(
    measures: list[ET.Element], keys: list[int], inst: Instrument,
    layout: list[tuple[int, int]], sections: set[int], rep: CleanupReport,
) -> None:
    divisions = 1
    read = true = (inst.clefs[0][0], inst.clefs[0][1], 0)
    time: tuple[int, int] | None = None
    written_key: int | None = None
    tie_alter: dict[tuple[str, int], int] = {}

    for i, m in enumerate(measures):
        # ---- key: drop every read key, write the decided one where it changes
        for attrs in m.findall("attributes"):
            for k in attrs.findall("key"):
                attrs.remove(k)
                rep.keys_removed += 1
        if keys[i] != written_key:
            k = ET.Element("key")
            ET.SubElement(k, "fifths").text = str(keys[i])
            insert_in_attributes(first_attributes(m), k)
            rep.keys_removed -= 1  # this one is kept, not removed
            rep.keys.append((i + 1, keys[i]))
            written_key = keys[i]
        fifths = keys[i]

        # ---- clef at a system start that Audiveris didn't write: it either
        #      re-read the same clef, or missed it and silently assumed treble
        page, system = layout[i]
        info = BarInfo(number=i + 1, page=page, system=system)
        system_start = i > 0 and layout[i] != layout[i - 1]
        if system_start and read != AUDIVERIS_DEFAULT_CLEF and not _leading_clef(m):
            notes = system_notes(measures, i, layout)
            same = out_of_range(notes, read, true_clef(read, inst), inst)
            dflt = AUDIVERIS_DEFAULT_CLEF
            fallback = out_of_range(notes, dflt, true_clef(dflt, inst), inst)
            if fallback < same:
                read = dflt
                rep.clefs_missed += 1
                if true_clef(read, inst) != true:
                    true = true_clef(read, inst)
                    c = ET.Element("clef")
                    write_clef(c, true)
                    insert_in_attributes(first_attributes(m), c)

        memory: dict[tuple[str, int], int] = {}
        pos = Fraction(0)
        length = Fraction(0)
        for el in list(m):
            if el.tag == "attributes":
                if el.findtext("divisions"):
                    divisions = int(el.findtext("divisions"))
                ts = el.find("time")
                if ts is not None and ts.findtext("beats"):
                    try:
                        time = (int(ts.findtext("beats")), int(ts.findtext("beat-type")))
                    except ValueError:
                        time = None
                for c in el.findall("clef"):
                    read = read_clef(c)
                    new_true = true_clef(read, inst)
                    if new_true != read:
                        rep.clefs_fixed += 1
                    if new_true == true and i > 0:
                        el.remove(c)  # redundant: same as the clef in force
                    else:
                        write_clef(c, new_true)
                    true = new_true
                if len(el) == 0:
                    m.remove(el)
            elif el.tag == "note":
                if el.find("chord") is None and el.find("grace") is None:
                    dur = Fraction(int(el.findtext("duration") or 0), divisions)
                    pos += dur
                p = el.find("pitch")
                if p is not None:
                    step, octave = p.findtext("step"), int(p.findtext("octave"))
                    shift = clef_bottom_line(true) - clef_bottom_line(read)
                    if shift:
                        d = diatonic(step, octave) + shift
                        step, octave = STEPS[d % 7], d // 7
                        p.find("step").text, p.find("octave").text = step, str(octave)
                        rep.notes_moved += 1
                    old_alter = int(float(p.findtext("alter") or 0))
                    acc = el.findtext("accidental")
                    ties = {t.get("type") for t in el.findall("tie")}
                    if acc in ACCIDENTAL_ALTER:
                        alter = ACCIDENTAL_ALTER[acc]
                        memory[(step, octave)] = alter
                    elif "stop" in ties and (step, octave) in tie_alter:
                        alter = tie_alter[(step, octave)]
                    elif (step, octave) in memory:
                        alter = memory[(step, octave)]
                    else:
                        alter = key_alter(fifths, step)
                    if "start" in ties:
                        tie_alter[(step, octave)] = alter
                    if alter != old_alter:
                        rep.alters_changed += 1
                    a = p.find("alter")
                    if alter == 0:
                        if a is not None:
                            p.remove(a)
                    else:
                        if a is None:
                            a = ET.Element("alter")
                            p.insert(1, a)  # step, alter, octave
                        a.text = str(alter)
                    lo, hi = inst.range
                    if not lo <= midi(step, alter, octave) <= hi:
                        el.set("color", RANGE_COLOR)
                        info.out_of_range += 1
            elif el.tag == "backup":
                pos -= Fraction(int(el.findtext("duration") or 0), divisions)
            elif el.tag == "forward":
                pos += Fraction(int(el.findtext("duration") or 0), divisions)
            length = max(length, pos)

        # ---- duration check
        if time:
            expected = Fraction(time[0] * 4, time[1])
            info.expected, info.actual = _ql(expected), _ql(length)
            edge = i == 0 or i == len(measures) - 1 or i in sections
            if length != expected and not (edge and length < expected):
                info.flagged = True
                for n in m.findall("note"):
                    if n.get("color") != RANGE_COLOR:
                        n.set("color", FLAG_COLOR)
        rep.bars.append(info)


def _leading_clef(m: ET.Element) -> bool:
    """Does the bar start with a clef (before its first note)?"""
    for el in m:
        if el.tag == "note":
            return False
        if el.tag == "attributes" and el.find("clef") is not None:
            return True
    return False


def movement_page_starts(omr: Path) -> list[bool]:
    """For each movement Audiveris exported, whether it starts at the top of a
    page, read from the book.xml inside the .omr project."""
    with zipfile.ZipFile(omr) as z:
        book = ET.fromstring(z.read("book.xml"))
    starts = [True]  # the first movement starts the book
    for sheet in book.findall("sheet"):
        for k, page in enumerate(sheet.findall("page")):
            if page.get("movement-start") == "true":
                starts.append(k == 0)
    return starts


def cleanup(
    mxl_files: list[Path], inst: Instrument, out_path: Path, omr: Path | None = None,
) -> CleanupReport:
    rep = CleanupReport(instrument=inst.name)
    page_starts = movement_page_starts(omr) if omr else None
    root, layout = merge([load_mxl(p) for p in mxl_files], page_starts)
    measures = root.find("part").findall("measure")
    keys = decide_keys(measures)
    clean_text(root, rep)
    fix_measures(measures, keys, inst, layout, section_starts(measures), rep)
    set_instrument(root, inst)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    with open(out_path, "wb") as f:
        f.write(b'<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write(
            b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
            b'"http://www.musicxml.org/dtds/partwise.dtd">\n'
        )
        f.write(ET.tostring(root, encoding="utf-8"))
    out_path.with_suffix(".report.json").write_text(
        json.dumps({**asdict(rep), "flagged": [b.number for b in rep.flagged]}, indent=1)
    )
    return rep
