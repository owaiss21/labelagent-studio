"""Which contour does the app keep (first in OpenCV order vs largest), and how close is eps*perimeter simplification (raster IoU with the app's polygon, vertex counts)?"""
import json, sys
import numpy as np, cv2
ORC = sys.argv[1]; L = np.load("sam2_logits.npy")
d = json.load(open(ORC)); H0, W0 = d["imageHeight"], d["imageWidth"]
polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
def fill(pts): m = np.zeros((H0, W0), np.uint8); cv2.fillPoly(m, [np.asarray(pts, np.int32).reshape(-1, 1, 2)], 1); return m.astype(bool)
def iou(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else 1.0
for i, p in enumerate(polys):
    o = np.array(p["points"], np.int32).reshape(-1, 2); om = fill(o)
    m = (cv2.resize(L[i], (W0, H0), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for name, c in [("first", cs[0]), ("last", cs[-1]), ("largest", max(cs, key=cv2.contourArea))]:
        a = cv2.approxPolyDP(c, 0.001 * cv2.arcLength(c, True), True).reshape(-1, 2)
        out.append(f"{name}: n={len(a):3d} rasterIoU={iou(fill(a), om):.3f}")
    print(f"obj{i} {p['label']:6s} app_n={len(o):3d} contours={len(cs):2d} | " + " | ".join(out))
