"""Find which input detail makes the model reproduce the app's scores. One change at a time vs base recipe, 4 images."""
import json, sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ = sys.argv[1], sys.argv[2]
CASES = [a.split("|") for a in sys.argv[3:]]
tok = Tokenizer.from_file(TOKJ)
import os
OPT = {"disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL, "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED, "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}
so = ort.SessionOptions(); so.graph_optimization_level = OPT[os.environ.get("OPTLEVEL", "all")]
if os.environ.get("THREADS"): so.intra_op_num_threads = int(os.environ["THREADS"])
sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406]); STD = np.array([0.229, 0.224, 0.225]); SPECIAL = {101, 102, 1012, 1029}
def text_inputs(prompt, v):
    cap = prompt.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
    if v.get("caption") == "spaced": cap = " . ".join(p for p in prompt.lower().strip().strip(".").split(".")) + " ."
    ids = np.array(tok.encode(cap).ids, np.int64); n = len(ids)
    am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
        prev = i
    att = np.ones(n, bool); tt = np.zeros(n, np.int64)
    if v.get("pos") == "arange": pos = np.arange(n, dtype=np.int64)
    if v.get("mask") == "all": am = np.ones((n, n), bool)
    if v.get("mask") == "eye": am = np.eye(n, dtype=bool)
    L = 256 if v.get("pad256") else n
    def padv(a, val, two=False):
        out = np.full((L, L) if two else (L,), val, a.dtype)
        out[:n, :n] = a if two else None or out[:n, :n]
        return out
    ids2 = np.zeros(L, np.int64); ids2[:n] = ids; att2 = np.zeros(L, bool); att2[:n] = att
    tt2 = np.zeros(L, np.int64); pos2 = np.zeros(L, np.int64); pos2[:n] = pos
    am2 = np.zeros((L, L), bool); am2[:n, :n] = am
    if L > n: am2[n:, n:] = np.eye(L - n, dtype=bool) if v.get("padeye") else False
    return ids2[None], att2[None], tt2[None], pos2[None], am2[None]
def detect(path, prompt, v, thr=0.30):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
    r = cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR)
    a = ((r.astype(np.float64) / 255 - MEAN) / STD) if v.get("norm") == "f64" else ((r.astype(np.float32) / 255 - MEAN.astype(np.float32)) / STD.astype(np.float32))
    ids, am, tt, pos, tm = text_inputs(prompt, v)
    lg, bx = sess.run(None, {"img": a.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids, "attention_mask": am, "token_type_ids": tt, "position_ids": pos, "text_token_mask": tm})
    sig = 1 / (1 + np.exp(-lg[0])); k = sig.max(1) > thr; b = bx[0][k]; sc = sig[k].max(1)
    xy = np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1) * [W, H, W, H]
    xy = np.trunc(xy); xy[:, [0, 2]] = np.clip(xy[:, [0, 2]], 0, W - 1); xy[:, [1, 3]] = np.clip(xy[:, [1, 3]], 0, H - 1)
    return xy, sc
VARIANTS = {"base": {}, "f64norm": {"norm": "f64"}, "pad256": {"pad256": 1}, "pad256+eye": {"pad256": 1, "padeye": 1},
            "pos_arange": {"pos": "arange"}, "mask_all": {"mask": "all"}, "mask_eye": {"mask": "eye"}, "caption_spaced": {"caption": "spaced"}}
for name, v in VARIANTS.items():
    tot_o = tot_m = ex = 0; serr = []; worst = []
    for path, prompt, orc in CASES:
        o = json.load(open(orc))["shapes"]
        ob = np.array([[s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]] for s in o]); osc = np.array([s["score"] for s in o])
        xy, sc = detect(path, prompt, v); tot_o += len(ob); tot_m += len(xy)
        for b, s in zip(ob, osc):
            if len(xy) == 0: worst.append(99); continue
            d = np.abs(xy - b).max(1); j = d.argmin(); worst.append(d[j]); ex += int(d[j] == 0); serr.append(abs(sc[j] - s))
    print(f"opt={os.environ.get('OPTLEVEL','all')} thr={os.environ.get('THREADS','default')} {name:15s} boxes app={tot_o} mine={tot_m} exact={ex}/{tot_o} meanWorstErr={np.mean(worst):.2f}px maxErr={max(worst):.0f} meanScoreErr={np.mean(serr):.4f}", flush=True)
