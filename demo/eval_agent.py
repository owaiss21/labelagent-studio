"""AP of an agent-trained detector against human labels.
usage: eval_agent.py weights.pt eval_dir map.json [iou ...]
  eval_dir  has images/ and labels/ (YOLO txt); map.json maps trained class name -> human class id, e.g. {"hard_hat": 0, "no_hard_hat": 1}
Prints AP per mapped class at each IoU (default 0.5 and 0.3), 101-point interpolation.
"""
import json, sys
from pathlib import Path
import numpy as np
from ultralytics import YOLO

weights, root, mapping = sys.argv[1], Path(sys.argv[2]), json.load(open(sys.argv[3]))
ious = [float(x) for x in sys.argv[4:]] or [0.5, 0.3]
model = YOLO(weights)
names = model.names


def xyxy(xc, yc, w, h):
    return [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


imgs = sorted((root / "images").iterdir())
gts, preds = {}, {}
for img in imgs:
    lab = root / "labels" / (img.stem + ".txt")
    gts[img.stem] = [(int(l.split()[0]), xyxy(*map(float, l.split()[1:]))) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
for r, img in zip(model.predict([str(i) for i in imgs], conf=0.001, imgsz=416, device=0, verbose=False, stream=True), imgs):
    h, w = r.orig_shape
    preds[img.stem] = [(mapping[names[int(c)]], float(s), [x / d for x, d in zip(bb, (w, h, w, h))])
                       for c, s, bb in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()) if names[int(c)] in mapping]


def ap(cls, thr):
    dets = sorted([(s, st, b) for st, ps in preds.items() for c, s, b in ps if c == cls], key=lambda d: -d[0])
    n_gt = sum(1 for g in gts.values() for c, _ in g if c == cls)
    used = {st: set() for st in gts}
    tp = []
    for s, st, b in dets:
        best = max(((iou(b, g[1]), j) for j, g in enumerate(gts[st]) if g[0] == cls and j not in used[st]), default=(0, -1))
        if best[0] >= thr:
            used[st].add(best[1]); tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp); ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / max(1, n_gt); prec = ctp / np.maximum(1, ctp + cfp)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    return float(np.mean([prec[np.searchsorted(rec, t, side="left")] if len(rec) and np.searchsorted(rec, t, side="left") < len(prec) else 0 for t in np.linspace(0, 1, 101)]))


human = {0: "helmet", 1: "head"}
for thr in ious:
    aps = {human.get(c, str(c)): ap(c, thr) for c in sorted(set(mapping.values()))}
    print(f"IoU {thr}: " + "  ".join(f"{k} AP={v:.3f}" for k, v in aps.items()) + f"  mAP={np.mean(list(aps.values())):.3f}")
