"""scoreswap command line.

    scoreswap --score SCORE.pdf --part PART.pdf [--staff N] [--out OUT.pdf]

Writes OUT.pdf (the score with the part's bars on its staff) and
OUT_review.html (what to check), and OUT_run.json (the inputs and
options, for scripts/promote.py). Intermediate files go to --work
(default: an "OUT_work" folder next to OUT.pdf) and are reused on
later runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import pymupdf

from .cleanup import erase_label, remove_stamps
from .compose import compose
from .cues import remove_cues
from .document import Document
from .match import match_part
from .prepare import TARGET_DPI
from .review import build_review


def _compact(img):
    """Pure white paper and 8 grey levels: looks the same in print, and
    compresses ~6x better than a raw scan."""
    out = (img // 32 * 32).astype(img.dtype)
    out[img > 200] = 255
    return out


def write_pdf(pages: dict, out: Path, dpi: int = TARGET_DPI) -> None:
    doc = pymupdf.open()
    for n in sorted(pages):
        img = _compact(pages[n])
        ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        h, w = img.shape[:2]
        page = doc.new_page(width=w * 72 / dpi, height=h * 72 / dpi)
        page.insert_image(page.rect, stream=buf.tobytes())
    doc.save(out, deflate=True, garbage=3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="scoreswap",
        description="Replace one staff of a score with the bars of a separate part.",
    )
    ap.add_argument("--score", required=True, type=Path, help="score PDF")
    ap.add_argument("--part", required=True, type=Path, help="part PDF (one staff per line)")
    ap.add_argument("--staff", type=int, help="which staff of each score system is the part's instrument "
                    "(1 = top). Default: found automatically")
    ap.add_argument("--staves", type=int, help="staves per score system. Default: detected")
    ap.add_argument("--out", type=Path, help="output PDF (default: <score>_scoreswap.pdf)")
    ap.add_argument("--work", type=Path, help="folder for intermediate files")
    ap.add_argument("--label", choices=["keep", "first-line", "erase"], default="keep",
                    help="instrument name left of the replaced staff: keep it, keep only its first line "
                    "(drops e.g. '(written in C)'), or erase it. Default: keep")
    ap.add_argument("--keep-cues", action="store_true",
                    help="don't remove cue notes (other instruments' notes printed small in the part)")
    ap.add_argument("--keep-stamps", action="store_true",
                    help="don't remove marks repeated in a corner of most pages (scanner-app watermarks)")
    args = ap.parse_args(argv)

    out = args.out or args.score.with_name(args.score.stem + "_scoreswap.pdf")
    work = args.work or out.with_name(out.stem + "_work")
    score = Document(args.score, work / "score", staves_per_system=args.staves)
    part = Document(args.part, work / "part", staves_per_system=1)

    print("detecting layout...")
    print(f"  score: {len(score.pages)} pages, {score.staves_per_system} staves per system")
    print(f"  part:  {len(part.pages)} pages, {len(part.bars(0))} bars")
    for w in score.warnings + part.warnings:
        print("  warning:", w)

    print("matching bars...")
    staff = args.staff - 1 if args.staff else None
    al, ranked = match_part(part, score, staff)
    print(f"  part is staff {al.staff + 1} of {score.staves_per_system}"
          + ("" if args.staff else f" (fit: " + ", ".join(f"{r.staff + 1}={r.mean_cost:.2f}" for r in ranked) + ")"))
    print(f"  {len(al.score_bars)} score bars, {len(al.part_bars)} part bars, {len(al.doubtful)} doubtful matches")

    cue_bars: set[int] = set()
    if not args.keep_cues:
        cues = remove_cues(part, score, al)
        cue_bars = cues.bars
        print(f"  cue notes: {len(cues.bars)} bar(s) of cue kept as the score's rests, {cues.groups} group(s) erased")
    print("composing...")
    pages, actions = compose(score, part, al, cue_bars)
    if args.label != "keep":
        print(f"  label: {erase_label(pages, score, al.staff, args.label)} line(s) erased")
    if not args.keep_stamps:
        for stamp in remove_stamps(pages, score):
            print(f"  removed a repeated mark ({stamp.corner}) from {len(stamp.pages)} pages")
    write_pdf(pages, out)
    review = out.with_name(out.stem + "_review.html")
    build_review(score, part, al, pages, actions, ranked, review, f"scoreswap: {args.part.stem} into {args.score.stem}")
    run = out.with_name(out.stem + "_run.json")
    run.write_text(json.dumps({
        "score": str(args.score.resolve()), "part": str(args.part.resolve()),
        "options": options(args),
    }, indent=2, ensure_ascii=False))
    print(f"wrote {out}")
    print(f"wrote {review}")
    return 0


def options(args: argparse.Namespace) -> list[str]:
    """The options that change the result, to rerun it the same way."""
    out = []
    if args.staff:
        out += ["--staff", str(args.staff)]
    if args.staves:
        out += ["--staves", str(args.staves)]
    if args.label != "keep":
        out += ["--label", args.label]
    if args.keep_stamps:
        out.append("--keep-stamps")
    if args.keep_cues:
        out.append("--keep-cues")
    return out


if __name__ == "__main__":
    sys.exit(main())
