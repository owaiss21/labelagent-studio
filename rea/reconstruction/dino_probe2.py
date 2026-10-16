"""Refine: resize rule, interpolation, padding, rounding. Score = oracle boxes matched exactly (integer coords)."""
import json, sys, itertools
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, IMG, ORACLE, TOKJ = sys.argv[1:5]
PROMPT = sys.argv[5] if len(sys.argv) > 5 else "person.chair.tv"
THR = 0.30
tok = Tokenizer.from_file(TOKJ)
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
bgr = cv2.imread(IMG); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
oracle = json.load(open(ORACLE))["shapes"]
ob = np.array([[s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]] for s in oracle], float)
osc = np.array([s["score"] for s in oracle])
SPECIAL = {101, 102, 1012, 1029}
def text_inputs(caption):
    ids = np.array(tok.encode(caption).ids, np.int64); n = len(ids)
    am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
        prev = i
    return ids[None], np.ones((1, n), bool), np.zeros((1, n), np.int64), pos[None], am[None]
cap = PROMPT.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
TI = text_inputs(cap)
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
TW, TH = 1200, 800
INTERP = {"cv2_linear": cv2.INTER_LINEAR, "cv2_area": cv2.INTER_AREA, "cv2_cubic": cv2.INTER_CUBIC}
def make(fit, interp, padmode):
    if fit == "squash":
        a = cv2.resize(rgb, (TW, TH), interpolation=INTERP[interp]).astype(np.float32) / 255
        a = (a - MEAN) / STD; return a, (W / TW, H / TH, 0, 0)
    s = min(TW / W, TH / H); nw, nh = round(W * s), round(H * s)
    a = cv2.resize(rgb, (nw, nh), interpolation=INTERP[interp]).astype(np.float32) / 255
    a = (a - MEAN) / STD
    pv = 0.0 if padmode == "zero_after" else None
    canvas = np.zeros((TH, TW, 3), np.float32) if padmode == "zero_after" else np.tile(((0 - MEAN) / STD).astype(np.float32), (TH, TW, 1))
    ox, oy = (0, 0) if fit == "pad_tl" else ((TW - nw) // 2, (TH - nh) // 2)
    canvas[oy:oy+nh, ox:ox+nw] = a
    return canvas, (1 / s, 1 / s, ox, oy)
def infer(canvas, back):
    x = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    ids, am, tt, pos, tm = TI
    lg, bx = sess.run(None, {"img": x, "input_ids": ids, "attention_mask": am, "token_type_ids": tt, "position_ids": pos, "text_token_mask": tm})
    sig = 1 / (1 + np.exp(-lg[0])); k = sig.max(1) > THR; b = bx[0][k]; sc = sig[k].max(1)
    xy = np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1) * [TW, TH, TW, TH]
    sx, sy, ox, oy = back
    xy = np.stack([(xy[:,0]-ox)*sx, (xy[:,1]-oy)*sy, (xy[:,2]-ox)*sx, (xy[:,3]-oy)*sy], 1)
    return xy, sc
def rnd(xy, how):
    f = {"round": np.round, "floor": np.floor, "trunc": np.trunc}[how]
    r = f(xy)
    r[:, [0, 2]] = np.clip(r[:, [0, 2]], 0, W - 1); r[:, [1, 3]] = np.clip(r[:, [1, 3]], 0, H - 1); return r
rows = []
for fit, interp, padmode in itertools.product(["squash", "pad_tl", "pad_center"], INTERP, ["zero_after", "zero_before"]):
    if fit == "squash" and padmode == "zero_before": continue
    canvas, back = make(fit, interp, padmode); xy, sc = infer(canvas, back)
    for how in ["round", "floor", "trunc"]:
        r = rnd(xy, how); exact = 0; maxdiff = []
        for o in ob:
            d = np.abs(r - o).max(1) if len(r) else np.array([99]); exact += int(d.min() == 0); maxdiff.append(d.min())
        sdiff = np.mean([np.abs(sc - s).min() for s in osc]) if len(sc) else 9
        rows.append((exact, -float(np.mean(maxdiff)), len(r), fit, interp, padmode, how, sdiff))
rows.sort(reverse=True)
for r in rows[:12]: print(f"exact={r[0]:2d}/{len(ob)} meanMaxCoordErr={-r[1]:.2f} n={r[2]} fit={r[3]} interp={r[4]} pad={r[5]} round={r[6]} score_err={r[7]:.5f}")
