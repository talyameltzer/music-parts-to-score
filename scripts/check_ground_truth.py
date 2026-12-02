"""Rerun every confirmed case in ground_truth/ and compare with its output.

    .venv/bin/python scripts/check_ground_truth.py [CASE ...]
    .venv/bin/python scripts/check_ground_truth.py --accept CASE [--note TEXT]

Each ground_truth/<case>/ holds input/ (score and part), output/ (the
preferred result a person confirmed), acceptable/ (other results a person
accepted, may be empty) and case.json (the files and options).

The case is rerun with the current code into output/ground_truth_check/<case>/,
never into ground_truth/. A page passes if it is the preferred page or the
same page of an accepted result; pages that are only acceptable are listed.
Changed pages are listed and saved as images (preferred | new | differences
in red). Exit status 1 if any page changed.

--accept copies the last check run of CASE into its acceptable/ folder, after
a person looked at the changed pages and found them acceptable.
"""

from __future__ import annotations

import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
GT = ROOT / "ground_truth"
CHECK = ROOT / "output" / "ground_truth_check"
DPI = 100
DIFF = 64  # grey levels: smaller differences are not a change


def render(pdf: Path) -> list[np.ndarray]:
    pages = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
            pages.append(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy())
    return pages


def diff_image(a: np.ndarray, b: np.ndarray, changed: np.ndarray) -> np.ndarray:
    import cv2
    mark = cv2.cvtColor(np.minimum(a, b), cv2.COLOR_GRAY2BGR)
    mark[changed] = (0, 0, 255)
    return np.hstack([cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), cv2.cvtColor(b, cv2.COLOR_GRAY2BGR), mark])


def check(case_dir: Path) -> bool:
    import cv2
    case = json.loads((case_dir / "case.json").read_text())
    name = case_dir.name
    work = CHECK / name
    work.mkdir(parents=True, exist_ok=True)
    new = work / Path(case["output"]).name
    cmd = [str(ROOT / ".venv" / "bin" / "scoreswap"),
           "--score", str(case_dir / case["score"]), "--part", str(case_dir / case["part"]),
           "--out", str(new), *case.get("options", [])]
    print(f"{name}: running scoreswap...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        print(f"{name}: FAILED to run\n{r.stdout[-2000:]}{r.stderr[-3000:]}")
        return False
    old_pages, new_pages = render(case_dir / case["output"]), render(new)
    accepted = [(f.name, render(f)) for f in sorted((case_dir / "acceptable").glob("*.pdf"))]
    for f in work.glob("diff_p*.png"):
        f.unlink()
    if len(old_pages) != len(new_pages):
        print(f"{name}: CHANGED, {len(old_pages)} confirmed pages vs {len(new_pages)} now")
        return False
    changed_pages, acceptable_pages = [], []
    for i, (a, b) in enumerate(zip(old_pages, new_pages), start=1):
        if same(a, b):
            continue
        ok = next((n for n, pages in accepted if len(pages) >= i and same(pages[i - 1], b)), None)
        if ok:
            acceptable_pages.append((i, ok))
            continue
        if a.shape != b.shape:
            changed_pages.append((i, "page size differs"))
            continue
        changed = np.abs(a.astype(int) - b.astype(int)) > DIFF
        changed_pages.append((i, f"{int(changed.sum())} pixels differ from the preferred page"))
        cv2.imwrite(str(work / f"diff_p{i:02d}.png"), diff_image(a, b, changed))
    if acceptable_pages:
        print(f"{name}: {len(acceptable_pages)} page(s) differ from the preferred result but were accepted:")
        for i, n in acceptable_pages:
            print(f"  page {i}: as in acceptable/{n}")
    if not changed_pages:
        print(f"{name}: OK ({len(new_pages)} pages)")
        return True
    print(f"{name}: CHANGED on {len(changed_pages)} page(s); images in {work}")
    for i, what in changed_pages:
        print(f"  page {i}: {what}")
    return False


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and not (np.abs(a.astype(int) - b.astype(int)) > DIFF).any()


def accept(name: str, note: str) -> int:
    case_dir = GT / name
    case = json.loads((case_dir / "case.json").read_text())
    new = CHECK / name / Path(case["output"]).name
    if not new.exists():
        print(f"no check run of {name} found: run the check first")
        return 1
    dest = case_dir / "acceptable"
    dest.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    target = dest / f"{stamp}.pdf"
    shutil.copy2(new, target)
    notes = case.setdefault("acceptable", {})
    notes[target.name] = note or "accepted after review"
    (case_dir / "case.json").write_text(json.dumps(case, indent=2, ensure_ascii=False))
    print(f"added {target}")
    return 0


def main(names: list[str]) -> int:
    if names and names[0] == "--accept":
        if len(names) < 2:
            print("usage: check_ground_truth.py --accept CASE [--note TEXT]")
            return 1
        note = names[names.index("--note") + 1] if "--note" in names else ""
        return accept(names[1], note)
    cases = sorted(d for d in GT.iterdir() if (d / "case.json").exists()) if GT.exists() else []
    if names:
        cases = [c for c in cases if c.name in names]
    if not cases:
        print("no ground-truth cases found")
        return 1
    ok = [check(c) for c in cases]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
