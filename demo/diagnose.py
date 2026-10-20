"""Per-class error analysis of predicted YOLO labels against the human boxes, with contact sheets.
usage: diagnose.py samples.json yolo_dir out_dir images_dir [iou]
Writes out_dir/<class>_{fp,fn}.jpg (crops with margin, 8 per row) and out_dir/summary.json.
Classes in the human labels: helmet, head, person. Predicted class ids use the same order.
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw

samples = {Path(s["filepath"]).stem: s for s in json.load(open(sys.argv[1]))["samples"]}
pred_dir, out = Path(sys.argv[2]), Path(sys.argv[3])
images_dir = Path(sys.argv[4])
IOU = float(sys.argv[5]) if len(sys.argv) > 5 else 0.5
classes = ["helmet", "head", "person"]
out.mkdir(parents=True, exist_ok=True)


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


errors = {(c, k): [] for c in range(3) for k in ("fp", "fn")}
for f in sorted(pred_dir.glob("*.txt")):
    s = samples[f.stem]
    gt = [(classes.index(d["label"]), [d["bounding_box"][0], d["bounding_box"][1], d["bounding_box"][0] + d["bounding_box"][2], d["bounding_box"][1] + d["bounding_box"][3]]) for d in s["ground_truth"]["detections"]]
    pr = []
    for line in f.read_text().splitlines():
        if line.strip():
            c, x, y, w, h = line.split(); x, y, w, h = map(float, (x, y, w, h)); pr.append((int(c), [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
    used = set()
    for c, b in pr:
        best = max(((iou(b, g[1]), j) for j, g in enumerate(gt) if j not in used and g[0] == c), default=(0, -1))
        if best[0] >= IOU:
            used.add(best[1])
        else:
            other = max((iou(b, g[1]) for g in gt if g[0] != c), default=0)
            errors[(c, "fp")].append((f.stem, b, round(best[0], 2), round(other, 2)))
    for j, g in enumerate(gt):
        if j not in used:
            errors[(g[0], "fn")].append((f.stem, g[1], 0, 0))


def sheet(items, path, size=96, per_row=8, limit=64):
    if not items:
        return
    rows = (min(len(items), limit) + per_row - 1) // per_row
    img = Image.new("RGB", (per_row * size, rows * size), "white")
    for k, (stem, b, _, _) in enumerate(items[:limit]):
        src = Image.open(next(images_dir.glob(stem + ".*"))).convert("RGB")
        W, H = src.size
        bw, bh = (b[2] - b[0]) * W, (b[3] - b[1]) * H
        m = 0.25
        box = (max(0, (b[0] * W) - m * bw), max(0, (b[1] * H) - m * bh), min(W, (b[2] * W) + m * bw), min(H, (b[3] * H) + m * bh))
        crop = src.crop(tuple(int(v) for v in box)).resize((size, size))
        d = ImageDraw.Draw(crop)
        sx, sy = size / (box[2] - box[0]), size / (box[3] - box[1])
        d.rectangle([(b[0] * W - box[0]) * sx, (b[1] * H - box[1]) * sy, (b[2] * W - box[0]) * sx, (b[3] * H - box[1]) * sy], outline="red", width=2)
        img.paste(crop, ((k % per_row) * size, (k // per_row) * size))
    img.save(path, quality=90)


summary = {}
for (c, k), items in errors.items():
    summary[f"{classes[c]}_{k}"] = {"count": len(items), "near_miss_iou_0.1_to_thr": sum(1 for _, _, bi, _ in items if 0.1 <= bi < IOU), "overlaps_other_class": sum(1 for _, _, _, o in items if o >= IOU)}
    sheet(items, out / f"{classes[c]}_{k}.jpg")
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
