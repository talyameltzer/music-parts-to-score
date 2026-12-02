"""Debug helper: draw score/part bar pairs of an alignment as one image."""
import sys
from pathlib import Path
import glob
import cv2
import numpy as np
from scoreswap.document import Document
from scoreswap.match import align

def crop(doc, bars, h=110):
    a, b = bars[0], bars[-1]
    st = doc.staff(a); il = st.interline
    img = doc.image(a.page)
    xm = (a.x0 + b.x1) / 2
    y0, y1 = int(st.y_top(xm) - 3 * il), int(st.y_bottom(xm) + 3 * il)
    c = img[max(0, y0):y1, int(a.x0):int(b.x1)]
    return cv2.resize(c, (max(1, int(c.shape[1] * h / c.shape[0])), h))

def main(start, count, out, staff=2):
    pdf = lambda k: [x for x in glob.glob('chailley/*.pdf') if k in x.lower()][0]
    score = Document(pdf('full score'), Path('work/score')); part = Document(pdf('clarinet'), Path('work/clarinet'))
    from scoreswap.match import match_part
    al, _ = match_part(part, score, staff)
    rows = []
    for m in al.matches[start:start + count]:
        s = crop(score, [al.score_bars[j] for j in m.score]) if m.score else np.full((110, 50), 200, np.uint8)
        p = crop(part, [al.part_bars[i] for i in m.part]) if m.part else np.full((110, 50), 200, np.uint8)
        w = max(s.shape[1], p.shape[1]) + 10
        pad = lambda im: np.hstack([im, np.full((im.shape[0], w - im.shape[1]), 255, np.uint8)])
        cell = np.vstack([pad(s), np.full((4, w), 0, np.uint8), pad(p)])
        cell = cv2.cvtColor(cell, cv2.COLOR_GRAY2BGR)
        col = (0, 0, 220) if m.doubtful else (0, 150, 0)
        cv2.putText(cell, f"{m.kind} {m.cost:.2f} s{m.score[:1]}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        rows.append(cell)
    # wrap cells into lines of ~1800 px
    lines, cur = [], []
    for c in rows:
        if sum(x.shape[1] for x in cur) + c.shape[1] > 1800 and cur:
            lines.append(cur); cur = []
        cur.append(c)
    lines.append(cur)
    W = 1800
    imgs = [np.hstack(l + [np.full((l[0].shape[0], W - sum(x.shape[1] for x in l), 3), 255, np.uint8)]) for l in lines]
    cv2.imwrite(out, np.vstack(imgs))

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
