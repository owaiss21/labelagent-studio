"""labelcli ground vs the app's polygons: raster IoU per object, vertex counts."""
import json, subprocess, sys
import numpy as np, cv2
BIN, DET, TOK, ENC, DEC, IMG, PROMPT, ORC = sys.argv[1:9]
out = subprocess.run([BIN, "ground", DET, TOK, ENC, DEC, IMG, PROMPT], capture_output=True, text=True)
print(out.stderr.strip()[-300:])
mine = json.loads(out.stdout); d = json.load(open(ORC)); H, W = d["imageHeight"], d["imageWidth"]
polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
def fill(p): m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.asarray(p, np.int32).reshape(-1, 1, 2)], 1); return m.astype(bool)
ious = []
for m, p in zip(mine, polys):
    a, b = fill(m["polygon"]), fill(p["points"]); u = (a | b).sum(); i = (a & b).sum() / u if u else 1.0; ious.append(i)
    print(f"{m['label']:7s} rustPts={len(m['polygon']):3d} appPts={len(p['points']):3d} rasterIoU={i:.3f} maskPx={m['mask_pixels']}")
print(f"objects mine={len(mine)} app={len(polys)} meanIoU={np.mean(ious):.4f} median={np.median(ious):.4f} >=0.95: {sum(i >= 0.95 for i in ious)}/{len(ious)}")
