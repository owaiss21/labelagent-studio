"""Keep boxes whose review probability clears a per-class threshold.

usage: apply_review.py <review.json> <out_yolo_dir> <threshold>
  threshold: one number for every class, or JSON like {"0": 0.6, "1": 0.5}
"""
import json, sys
from pathlib import Path

review, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
raw = sys.argv[3]
thr = json.loads(raw) if raw.startswith("{") else float(raw)
out.mkdir(parents=True, exist_ok=True)
kept = total = 0
for stem, boxes in review.items():
    lines = []
    for c, xc, yc, w, h, p in boxes:
        total += 1
        t = thr[str(c)] if isinstance(thr, dict) else thr
        if p >= t:
            kept += 1
            lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
print(f"kept {kept}/{total}")
