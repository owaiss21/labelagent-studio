"""Per object: which simplification epsilon reproduces the app's vertex count, and how close is the app's polygon to my contour?"""
import json, sys
import numpy as np, cv2
ORC = sys.argv[1]; L = np.load("sam2_logits.npy")
d = json.load(open(ORC)); H0, W0 = d["imageHeight"], d["imageWidth"]
polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
for i, p in enumerate(polys):
    o = np.array(p["points"], np.int32).reshape(-1, 2)
    m = (cv2.resize(L[i], (W0, H0), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted(cs, key=cv2.contourArea, reverse=True)
    oa = abs(cv2.contourArea(o.reshape(-1, 1, 2)))
    info = []
    for k, c in enumerate(cs[:3]):
        peri = cv2.arcLength(c, True)
        ok = [e for e in np.arange(0.0002, 0.012, 0.0002) if len(cv2.approxPolyDP(c, e * peri, True)) == len(o)]
        info.append(f"c{k}: area={cv2.contourArea(c):.0f} peri={peri:.0f} n_raw={len(c)} eps_for_count={('%.4f-%.4f' % (ok[0], ok[-1])) if ok else 'none'}")
    print(f"obj{i} {p['label']:6s} app_pts={len(o)} app_area={oa:.0f} n_contours={len(cs)} | " + " | ".join(info))
