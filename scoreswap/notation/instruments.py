"""What we know about each instrument, used to correct OMR output.

clefs:     clefs the part can really use, as (sign, line). The first is the
           default; a recognised clef that isn't allowed is replaced by the
           allowed clef of the same family if there is one, else the default.
transpose: MusicXML <transpose> for transposing instruments (written pitch is
           stored, MuseScore shows concert or written pitch as you choose).
range:     lowest and highest *written* note as MIDI numbers (generous: includes
           the extreme high register). Notes outside it are certainly misread.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    key: str
    name: str
    abbreviation: str
    sound: str  # MusicXML <instrument-sound> id, lets MuseScore pick the instrument
    midi_program: int  # General MIDI program (1-based)
    clefs: tuple[tuple[str, int], ...]
    range: tuple[int, int]  # (lowest, highest) written MIDI note
    transpose: tuple[int, int] | None = None  # (diatonic, chromatic)


INSTRUMENTS: dict[str, Instrument] = {
    "flute": Instrument(  # C4-D7
        "flute", "Flute", "Fl.", "wind.flutes.flute", 74, (("G", 2),), (60, 98),
    ),
    "oboe": Instrument(  # Bb3-A6
        "oboe", "Oboe", "Ob.", "wind.reed.oboe", 69, (("G", 2),), (58, 93),
    ),
    "clarinet": Instrument(
        "clarinet", "Clarinet in B♭", "Cl.", "wind.reed.clarinet.bflat", 72,
        (("G", 2),), (52, 96), transpose=(-1, -2),  # written E3-C7
    ),
    "bassoon": Instrument(
        "bassoon", "Bassoon", "Bsn.", "wind.reed.bassoon", 71,
        (("F", 4), ("C", 4), ("G", 2)), (34, 76),  # Bb1-E5
    ),
}


def guess_instrument(filename: str) -> Instrument:
    low = filename.lower()
    aliases = {
        "flute": ("flute", "flûte", "fl."),
        "oboe": ("oboe", "hautbois", "htb"),
        "clarinet": ("clarinet", "clarinette"),
        "bassoon": ("bassoon", "basson", "fagott"),
    }
    for key, words in aliases.items():
        if any(w in low for w in words):
            return INSTRUMENTS[key]
    raise ValueError(f"can't tell the instrument from {filename!r}; pass it explicitly")
