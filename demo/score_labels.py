"""Score YOLO label files against the original boxes of the same images. usage: score_labels.py samples.json yolo_dir"""
import json, sys
from pathlib import Path
samples = {Path(s["filepath"]).stem: s for s in json.load(open(sys.argv[1]))["samples"]}
classes = ["helmet", "head", "person"]
IOU = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0
tp = [0]*3; fp = [0]*3; fn = [0]*3
for f in Path(sys.argv[2]).glob("*.txt"):
    s = samples[f.stem]
    gt = [(classes.index(d["label"]), [d["bounding_box"][0], d["bounding_box"][1], d["bounding_box"][0]+d["bounding_box"][2], d["bounding_box"][1]+d["bounding_box"][3]]) for d in s["ground_truth"]["detections"]]
    pr = []
    for line in f.read_text().split("\n"):
        if line.strip():
            c, x, y, w, h = line.split(); x, y, w, h = map(float, (x, y, w, h)); pr.append((int(c), [x-w/2, y-h/2, x+w/2, y+h/2]))
    used = set()
    for c, b in pr:
        best = max(((iou(b, g[1]), j) for j, g in enumerate(gt) if j not in used and g[0] == c), default=(0, -1))
        if best[0] >= IOU: used.add(best[1]); tp[c] += 1
        else: fp[c] += 1
    for j, g in enumerate(gt):
        if j not in used: fn[g[0]] += 1
for c, n in enumerate(classes):
    p = tp[c]/max(1, tp[c]+fp[c]); r = tp[c]/max(1, tp[c]+fn[c])
    print(f"{n:7s} tp={tp[c]:4d} fp={fp[c]:4d} fn={fn[c]:4d} precision={p:.3f} recall={r:.3f}")
