"""labelcli ground vs the app's polygons: raster IoU per object, vertex counts."""
import json, subprocess, sys
import numpy as np, cv2
BIN, DET, TOK, ENC, DEC, IMG, PROMPT, ORC = sys.argv[1:9]
out = subprocess.run([BIN, "ground", DET, TOK, ENC, DEC, IMG, PROMPT], capture_output=True, text=True)
print(out.stderr.strip()[-300:])
mine = json.loads(out.stdout); d = json.load(open(ORC)); H, W = d["imageHeight"], d["imageWidth"]
polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
def fill(p): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.asarray(p, np.int32).reshape(-1, 1, 2)], 1); return m.astype(bool)
rects = [s for s in d["shapes"] if s["shape_type"] == "rectangle"]
def biou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i / u if u > 0 else 0
ious = []; used = set()
for r, p in zip(rects, polys):
    rb = [r["points"][0][0], r["points"][0][1], r["points"][2][0], r["points"][2][1]]
    best = max(((biou(rb, m["bbox"]), j) for j, m in enumerate(mine) if j not in used and m["label"] == r["label"]), default=(0, -1))
    if best[1] < 0 or best[0] < 0.5: print(f"{r['label']:7s} no matching box"); ious.append(0.0); continue
    used.add(best[1]); m = mine[best[1]]
    a, b = fill(m["polygon"]), fill(p["points"]); u = (a | b).sum(); i = (a & b).sum() / u if u else 1.0; ious.append(i)
    print(f"{m['label']:7s} boxIoU={best[0]:.3f} rustPts={len(m['polygon']):3d} appPts={len(p['points']):3d} polygonRasterIoU={i:.3f}")
print(f"objects mine={len(mine)} app={len(polys)} meanIoU={np.mean(ious):.4f} median={np.median(ious):.4f} >=0.95: {sum(i >= 0.95 for i in ious)}/{len(ious)}")
