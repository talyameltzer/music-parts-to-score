# scoreswap

Replace one staff of a scanned score with the bars of a separate part.

The typical use: a full score prints a transposing instrument in concert pitch
(e.g. *Clarinette (écrit en ut)*), but you want to play from the score with
your part as written. scoreswap cuts each bar out of the part and pastes it
over the matching bar of the score, so the result is the score with your
written part in it. Nothing is transposed or re-engraved; it copies what the
part already shows. It works for any instrument and any direction (also a
concert-pitch part into a transposed score, or just a cleaner part).

## Install

```
python3 -m venv .venv
.venv/bin/pip install -e .
```

Needs Python 3.10+. No external programs.

## Use

```
scoreswap --score score.pdf --part clarinet.pdf --out score_clarinet.pdf
```

Writes:

- `score_clarinet.pdf`: the new score
- `score_clarinet_review.html`: open in a browser. Lists the places the
  program is unsure about (score bar before, part bar used, score bar after),
  then every page before/after. **Check these places**; the rest is usually right.
- `score_clarinet_run.json`: the inputs and options used (for `scripts/promote.py`)
- `score_clarinet_work/`: intermediate files, reused on reruns

Options:

| option | meaning |
|---|---|
| `--staff N` | the part's staff in each score system (1 = top). Default: found automatically, by trying every staff and keeping the one whose bars match the part best |
| `--staves N` | staves per score system. Default: detected |
| `--work DIR` | folder for intermediate files (cached; reruns are faster). Default: `OUT_work` next to the output |
| `--label MODE` | the instrument name left of the replaced staff: `keep` (default), `first-line` (keep the name, drop lines under it such as "(écrit en ut)" / "in C"), or `erase` |
| `--keep-cues` | by default, cue notes (another instrument's notes printed small in the part, e.g. "Clv.", "Fl.") are removed: see *How it works*; this keeps them |
| `--keep-stamps` | by default, marks repeated at the same place in a corner of most pages (a scanning app's watermark) are removed; this keeps them |

## How it works

1. **prepare**: render PDF pages at 300 dpi, remove scanner borders, straighten.
2. **detect**: find staves (followed in vertical strips, so curved scans
   work), group them into systems, find barlines. A barline crosses every
   staff of a system, while a note stem doesn't; on a single-staff part, a
   barline stops at the outer staff lines and has no notehead attached.
3. **match**: give every bar a fingerprint that doesn't change with
   transposition (number of noteheads; ink per column of the staff), and align
   the part's bars with each score staff by dynamic programming. The alignment
   allows a split or merged bar (a detection mistake on either side) and
   multi-bar rests in the part (one part bar covering several empty score
   bars).
4. **cues**: if the part prints cue notes with clearly smaller heads (a
   separate group in the part's head sizes; parts without one are left
   alone), a part bar of cue notes only, over a score bar of rests, keeps
   the score's bar (its rests), with the part's clef and key at a line
   start. In a bar the player also plays, the cue groups are erased, with
   their accidentals, dots and slurs, and the score's own rests at that place
   in the bar are put in, so you still see when to come in; grace-note-sized
   notes right before a normal note, or notes where the score's staff has
   notes, stay.
5. **compose**: warp each part bar so its staff lines land on the score
   staff's lines, stretch it to the score bar's width, and paste it, along
   with what's above and below the staff up to halfway to the neighbouring
   staves. At a score line start, the part's clef and key signature go in front.
   Rest bars are left alone.
6. **clean up**: optionally the replaced staff's label (`--label`), and
   repeated corner marks. Only marks away from the music are touched.
7. **review**: the HTML page described above.

Code: `scoreswap/` (`prepare`, `detect`, `barlines`, `layout`, `document`,
`match`, `cues`, `compose`, `review`, `cli`). `scoreswap/audiveris.py` can read
layout from an [Audiveris](https://github.com/Audiveris/audiveris) project
instead (not used by default). `scoreswap/notation/` is an earlier experiment:
OMR into editable MusicXML via Audiveris (optional extra: `pip install -e .[notation]`).

## Folders and regression checks

All three are kept out of git (the scans are copyrighted):

| folder | holds |
|---|---|
| `input/<piece>/` | score and part PDFs being worked on |
| `output/<piece>/` | results not yet confirmed, good or not |
| `ground_truth/<piece>/` | `input/`; `output/`, the preferred result a person proof-read and confirmed; `acceptable/`, other results a person accepted; and `case.json` (files, options, notes) |

When a result is confirmed as perfect:

```
.venv/bin/python scripts/promote.py output/<piece>/<name>.pdf --note "what was checked"
```

After any code change, check that confirmed results are still produced
(reruns every case into `output/ground_truth_check/` and compares page by
page; a page passes if it is the preferred page or the same page of an
accepted result; changed pages are saved as images):

```
.venv/bin/python scripts/check_ground_truth.py
```

If a person looks at the changed pages and finds them acceptable (though not
preferred), add the last check run to the accepted results:

```
.venv/bin/python scripts/check_ground_truth.py --accept <piece> --note "what changed and why it's fine"
```

## Limits (version 0.1)

- Printed / engraved music. Handwritten scores are untested.
- Single-staff parts (not piano, harp). The score may have multi-staff
  instruments, and the part's staff may be printed smaller than the others
  (up to two staff sizes per page).
- Every score system must show the part's staff (no "hidden empty staves").
- Text near the part's staff (tempo marks, rehearsal letters, cue names)
  comes along with the bar: a cue's name ("Clv.") stays when its notes are
  removed. A cue printed at normal size isn't recognised as one. A score rest
  is only put in where the pasted part left the spot empty, so some are
  missing, and a cue note can be left in. Bars where the part had cues need
  a manual check: do the rests add up to the bar, and is any cue note left?
- Slurs and ties are cut where bars meet.
- Where a barline was missed or invented in one of the documents, a bar or
  two around it can be misplaced. These places are listed in the review page.
