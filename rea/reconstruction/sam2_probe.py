"""Recover the box->mask->polygon behavior from the app's saved output (image 139). The app's own rectangles are used as prompts,
so detector noise is excluded. Candidates are swept; the oracle (app polygons rasterized) decides."""
import json, sys, itertools
import numpy as np, onnxruntime as ort, cv2
ENC, DEC, IMG, ORC = sys.argv[1:5]
d = json.load(open(ORC)); H0, W0 = d["imageHeight"], d["imageWidth"]
rects = [s for s in d["shapes"] if s["shape_type"] == "rectangle"]; polys = [s for s in d["shapes"] if s["shape_type"] == "polygon"]
assert [r["label"] for r in rects] == [p["label"] for p in polys], "order mismatch"
boxes = np.array([[r["points"][0][0], r["points"][0][1], r["points"][2][0], r["points"][2][1]] for r in rects], np.float32)
def raster(p): m = np.zeros((H0, W0), np.uint8); cv2.fillPoly(m, [np.array(p["points"], np.int32)], 1); return m.astype(bool)
omask = [raster(p) for p in polys]
enc = ort.InferenceSession(ENC, providers=["CPUExecutionProvider"]); dec = ort.InferenceSession(DEC, providers=["CPUExecutionProvider"])
print("enc in", [(i.name, i.shape) for i in enc.get_inputs()], "dec in", [(i.name, i.shape) for i in dec.get_inputs()], "dec out", [(o.name, o.shape) for o in dec.get_outputs()], flush=True)
rgb = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
def prep(mode):
    if mode == "squash_cv2": r = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    else:
        from PIL import Image; r = np.asarray(Image.fromarray(rgb).resize((1024, 1024), Image.BILINEAR))
    return ((r.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
def iou(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else 0
res = {}
for pm in ["squash_cv2", "squash_pil"]:
    f0, f1, emb = enc.run(None, {"image": prep(pm)})
    for lab in [(2, 3), (3, 2), (1, 1)]:
        pc = np.stack([boxes[:, [0, 1]] * [1024 / W0, 1024 / H0], boxes[:, [2, 3]] * [1024 / W0, 1024 / H0]], 1).astype(np.float32)
        pl = np.tile(np.array(lab, np.float32), (len(boxes), 1))
        outs = [dec.run(None, {"image_embed": emb, "high_res_feats_0": f0, "high_res_feats_1": f1, "point_coords": pc[i:i+1], "point_labels": pl[i:i+1],
                               "mask_input": np.zeros((1, 1, 256, 256), np.float32), "has_mask_input": np.zeros(1, np.float32)}) for i in range(len(boxes))]
        masks = np.concatenate([o[0] for o in outs]); ious = np.concatenate([o[1] for o in outs])
        if (pm, lab) == ("squash_cv2", (2, 3)): print("mask shape", masks.shape, "iou shape", ious.shape, flush=True)
        for sel in ["argmax_iou", "idx0", "idx1", "idx2"]:
            vals = []
            for i in range(len(boxes)):
                k = int(ious[i].argmax()) if sel == "argmax_iou" else int(sel[-1])
                m = cv2.resize(masks[i, k], (W0, H0), interpolation=cv2.INTER_LINEAR) > 0
                vals.append(iou(m, omask[i]))
            res[(pm, lab, sel)] = (float(np.mean(vals)), [round(v, 3) for v in vals])
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0])[:8]: print(f"{k}  meanIoU={v[0]:.4f}  per-object={v[1]}")
