"""Add a result a person confirmed as perfect to ground_truth/.

    .venv/bin/python scripts/promote.py output/<piece>/<name>.pdf [--case NAME] [--note TEXT]

Reads <name>_run.json (written by scoreswap next to its output) for the
inputs and options, and copies score, part, the PDF and its review page to
ground_truth/<case>/ (case name default: the output's folder name). From then
on scripts/check_ground_truth.py checks that the code still produces it.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="promote")
    ap.add_argument("output", type=Path, help="the confirmed output PDF")
    ap.add_argument("--case", help="case name (default: the output's folder name)")
    ap.add_argument("--note", default="", help="what was checked, known accepted flaws")
    args = ap.parse_args(argv)

    out = args.output.resolve()
    run_file = out.with_name(out.stem + "_run.json")
    if not run_file.exists():
        print(f"{run_file} not found: rerun scoreswap to produce it")
        return 1
    run = json.loads(run_file.read_text())
    case = ROOT / "ground_truth" / (args.case or out.parent.name)
    if case.exists():
        print(f"{case} already exists; remove it first to replace it")
        return 1
    (case / "input").mkdir(parents=True)
    (case / "output").mkdir()
    score, part = Path(run["score"]), Path(run["part"])
    shutil.copy2(score, case / "input" / score.name)
    shutil.copy2(part, case / "input" / part.name)
    shutil.copy2(out, case / "output" / out.name)
    review = out.with_name(out.stem + "_review.html")
    if review.exists():
        shutil.copy2(review, case / "output" / review.name)
    (case / "case.json").write_text(json.dumps({
        "score": f"input/{score.name}", "part": f"input/{part.name}",
        "output": f"output/{out.name}", "options": run["options"],
        "confirmed": f"{datetime.date.today()}" + (f", {args.note}" if args.note else ""),
    }, indent=2, ensure_ascii=False))
    print(f"added {case}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
