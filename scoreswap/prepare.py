"""Stage 1: render PDF pages to clean grayscale images for OMR.

For each page:
  - render at a target resolution (the PDFs are scans with varying embedded sizes)
  - convert to grayscale
  - crop away dark scanner borders (e.g. the oboe scans have black margins)
  - deskew small rotations using the staff lines
  - normalise contrast and write a PNG

Output: <out_dir>/pages/p01.png, p02.png, ... and a cleaned multi-page PDF
(<out_dir>/clean.pdf) that Audiveris reads as one book.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

# Audiveris works best when the staff interline is roughly 15-25 px;
# 300 dpi on an A4 part page gives about that.
TARGET_DPI = 300


def render_page(page: pymupdf.Page, dpi: int = TARGET_DPI) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()


def remove_scan_artifacts(gray: np.ndarray) -> np.ndarray:
    """Whiten scanner artifacts: solid dark slabs (scanner lid / shadow) and
    long thin lines touching the image edge (paper edges). Music symbols are
    never solid over a large area, and staves never touch the image edge."""
    H, W = gray.shape
    out = gray.copy()
    ink = (gray < 110).astype(np.uint8)

    # 1. solid regions: anything that survives an opening with a kernel larger
    #    than any music symbol (noteheads/beams are ~10-25 px at 300 dpi)
    k = max(41, W // 60)
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    solid = cv2.dilate(solid, np.ones((15, 15), np.uint8))
    out[solid > 0] = 255

    # 2. long thin lines touching the image edge (paper edges)
    ink = (out < 110).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        touches_edge = x <= 2 or y <= 2 or x + w >= W - 2 or y + h >= H - 2
        if touches_edge and (h > 0.25 * H or w > 0.25 * W):
            mask = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
            out[y : y + h, x : x + w][mask > 0] = 255
    return out


def crop_to_content(gray: np.ndarray, margin_frac: float = 0.03) -> np.ndarray:
    """Crop to the bounding box of the remaining ink, plus a white margin."""
    ink = (gray < 110).astype(np.uint8)
    # ignore specks when finding the extent
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return gray
    H, W = gray.shape
    m = int(margin_frac * W)
    x0, x1 = max(0, xs.min() - m), min(W, xs.max() + m)
    y0, y1 = max(0, ys.min() - m), min(H, ys.max() + m)
    return gray[y0:y1, x0:x1]


def estimate_skew(gray: np.ndarray) -> float:
    """Rotation (degrees) that makes the staff lines horizontal: the angle
    whose horizontal ink projection is sharpest (staff lines become narrow,
    tall peaks). Searched coarse-to-fine on a downscaled copy."""
    scale = 1000 / gray.shape[1]
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    h, w = ink.shape

    def sharpness(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        rot = cv2.warpAffine(ink, m, (w, h), flags=cv2.INTER_NEAREST)
        prof = rot.sum(axis=1).astype(np.float64)
        return float(np.sum(np.diff(prof) ** 2))

    best = 0.0
    for step, span in ((0.25, 4.0), (0.05, 0.3), (0.01, 0.06)):
        cands = np.arange(best - span, best + span + 1e-9, step)
        best = float(max(cands, key=sharpness))
    return best


def deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    angle = estimate_skew(gray)
    if abs(angle) < 0.05:
        return gray, angle
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    return out, angle


def normalise(gray: np.ndarray) -> np.ndarray:
    """Stretch contrast so paper is white and ink is black, without binarising
    (Audiveris does its own binarisation)."""
    lo, hi = np.percentile(gray, [1, 90])
    if hi - lo < 10:
        return gray
    out = (gray.astype(np.float32) - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def prepare(pdf_path: Path, out_dir: Path, dpi: int = TARGET_DPI) -> list[Path]:
    pages_dir = out_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    written: list[Path] = []
    for i, page in enumerate(doc, start=1):
        gray = render_page(page, dpi)
        gray = remove_scan_artifacts(gray)
        gray, angle = deskew(gray)
        gray = crop_to_content(gray)
        gray = normalise(gray)
        p = pages_dir / f"p{i:02d}.png"
        cv2.imwrite(str(p), gray)
        written.append(p)
        print(f"  page {i}: {gray.shape[1]}x{gray.shape[0]} px, skew {angle:+.2f}°")

    # one cleaned PDF so Audiveris treats the part as a single book
    clean = pymupdf.open()
    for p in written:
        h_px, w_px = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).shape
        # page size in points so that rendering at `dpi` gives back every pixel
        w_pt, h_pt = w_px * 72 / dpi, h_px * 72 / dpi
        pg = clean.new_page(width=w_pt, height=h_pt)
        pg.insert_image(pg.rect, filename=str(p))
    clean.save(out_dir / "clean.pdf")
    return written
