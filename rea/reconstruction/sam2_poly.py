"""Recover mask -> polygon: sweep mask upsampling, contour extraction and simplification; compare vertex lists with the app's polygons."""
import json, sys, itertools
import numpy as np, onnxruntime as ort, cv2
ENC, DEC, IMG, ORC = sys.argv[1:5]
d = json.load(open(ORC)); H0, W0 = d["imageHeight"], d["imageWidth"]
rects = [s for s in d["shapes"] if s["shape_type"] == "rectangle"]; polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
boxes = np.array([[r["points"][0][0], r["points"][0][1], r["points"][2][0], r["points"][2][1]] for r in rects], np.float32)
enc = ort.InferenceSession(ENC, providers=["CPUExecutionProvider"]); dec = ort.InferenceSession(DEC, providers=["CPUExecutionProvider"])
rgb = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB)
M = np.array([0.485, 0.456, 0.406], np.float32); S = np.array([0.229, 0.224, 0.225], np.float32)
x = ((cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 - M) / S).transpose(2, 0, 1)[None].astype(np.float32)
f0, f1, emb = enc.run(None, {"image": x})
logits = []
for b in boxes:
    pc = np.array([[[b[0] * 1024 / W0, b[1] * 1024 / H0], [b[2] * 1024 / W0, b[3] * 1024 / H0]]], np.float32)
    m, iou = dec.run(None, {"image_embed": emb, "high_res_feats_0": f0, "high_res_feats_1": f1, "point_coords": pc, "point_labels": np.array([[2, 3]], np.float32),
                            "mask_input": np.zeros((1, 1, 256, 256), np.float32), "has_mask_input": np.zeros(1, np.float32)})
    logits.append(m[0, int(iou[0].argmax())])
np.save("sam2_logits.npy", np.stack(logits))
def mask_from(l, how):
    if how == "lin_orig": return (cv2.resize(l, (W0, H0), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    if how == "bin_nearest": return cv2.resize((l > 0).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST)
    if how == "cubic_orig": return (cv2.resize(l, (W0, H0), interpolation=cv2.INTER_CUBIC) > 0).astype(np.uint8)
    if how == "lin_1024": return cv2.resize((cv2.resize(l, (1024, 1024), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST)
def poly(mask, eps, pick, method):
    cs, _ = cv2.findContours(mask * 255, cv2.RETR_EXTERNAL, method)
    if not cs: return None
    if pick == "largest": cs = [max(cs, key=cv2.contourArea)]
    out = []
    for c in cs:
        a = cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True) if eps > 0 else c
        out.append(a.reshape(-1, 2))
    return out
rows = []
for how, eps, pick, meth in itertools.product(["lin_orig", "bin_nearest", "cubic_orig", "lin_1024"], [0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005], ["largest", "all"],
                                              [("none", cv2.CHAIN_APPROX_NONE), ("simple", cv2.CHAIN_APPROX_SIMPLE)]):
    exact = 0; cd = []; cnt_diff = []
    for i, p in enumerate(polys):
        res = poly(mask_from(logits[i], how), eps, pick, meth[1])
        if res is None: cnt_diff.append(99); continue
        o = np.array(p["points"], np.int32).reshape(-1, 2)
        best = min(res, key=lambda r: abs(len(r) - len(o)))
        cnt_diff.append(abs(len(best) - len(o)))
        if len(best) == len(o) and any(np.array_equal(np.roll(best, k, 0), o) for k in range(len(o))): exact += 1
    rows.append((exact, -float(np.mean(cnt_diff)), how, eps, pick, meth[0]))
rows.sort(reverse=True)
print("oracle point counts:", [len(p["points"]) for p in polys])
for r in rows[:14]: print(f"exactPolygons={r[0]}/{len(polys)} meanAbsPointCountDiff={-r[1]:.2f} mask={r[2]} eps={r[3]} pick={r[4]} chain={r[5]}")
