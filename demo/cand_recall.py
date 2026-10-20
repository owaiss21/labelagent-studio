"""Class-agnostic candidate recall: how many human boxes (helmet or head) have any predicted box at IoU >= thr.
usage: cand_recall.py samples.json yolo_dir [iou ...]   (predicted class ids are ignored)
"""
import json, sys
from pathlib import Path
samples = {Path(s["filepath"]).stem: s for s in json.load(open(sys.argv[1]))["samples"]}
ious = [float(x) for x in sys.argv[3:]] or [0.5, 0.3]
def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0
hit = {t: {"helmet": 0, "head": 0} for t in ious}; tot = {"helmet": 0, "head": 0}; npred = 0
for f in Path(sys.argv[2]).glob("*.txt"):
    s = samples[f.stem]
    pr = []
    for line in f.read_text().splitlines():
        if line.strip():
            _, x, y, w, h = line.split(); x, y, w, h = map(float, (x, y, w, h)); pr.append([x-w/2, y-h/2, x+w/2, y+h/2])
    npred += len(pr)
    for d in s["ground_truth"]["detections"]:
        if d["label"] not in tot: continue
        b = d["bounding_box"]; g = [b[0], b[1], b[0]+b[2], b[1]+b[3]]
        tot[d["label"]] += 1
        for t in ious:
            if any(iou(p, g) >= t for p in pr): hit[t][d["label"]] += 1
print(f"boxes={npred} " + " | ".join(f"IoU{t}: helmet {hit[t]['helmet']}/{tot['helmet']} head {hit[t]['head']}/{tot['head']}" for t in ious))
