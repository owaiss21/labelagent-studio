"""Replicate the recovered recipe on several (image, prompt) pairs and score against the app's saved output."""
import json, sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ, THR = sys.argv[1], sys.argv[2], float(sys.argv[3])
CASES = [a.split("|") for a in sys.argv[4:]]          # image|prompt|oracle.json
tok = Tokenizer.from_file(TOKJ)
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
SPECIAL = {101, 102, 1012, 1029}
def text_inputs(prompt):
    cap = prompt.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
    ids = np.array(tok.encode(cap).ids, np.int64); n = len(ids)
    am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
        prev = i
    return ids[None], np.ones((1, n), bool), np.zeros((1, n), np.int64), pos[None], am[None]
def detect(path, prompt):
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
    a = (cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 - MEAN) / STD
    ids, am, tt, pos, tm = text_inputs(prompt)
    lg, bx = sess.run(None, {"img": a.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids, "attention_mask": am,
                             "token_type_ids": tt, "position_ids": pos, "text_token_mask": tm})
    sig = 1 / (1 + np.exp(-lg[0])); k = sig.max(1) > THR; b = bx[0][k]; sc = sig[k].max(1)
    xy = np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1) * [W, H, W, H]
    xy = np.trunc(xy); xy[:, [0, 2]] = np.clip(xy[:, [0, 2]], 0, W - 1); xy[:, [1, 3]] = np.clip(xy[:, [1, 3]], 0, H - 1)
    return xy, sc
for path, prompt, orc in CASES:
    o = json.load(open(orc))["shapes"]
    ob = np.array([[s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]] for s in o]); osc = np.array([s["score"] for s in o])
    xy, sc = detect(path, prompt)
    exact = 0; worst = []; serr = []
    for b, s in zip(ob, osc):
        if len(xy) == 0: worst.append(99); continue
        d = np.abs(xy - b).max(1); j = d.argmin(); worst.append(d[j]); exact += int(d[j] == 0); serr.append(abs(sc[j] - s))
    print(f"{path.split('/')[-1]:18s} prompt={prompt:26s} oracle={len(ob):2d} mine={len(xy):2d} exact={exact} meanMaxErr={np.mean(worst) if worst else 0:.2f}px maxErr={max(worst) if worst else 0:.0f}px meanScoreErr={np.mean(serr) if serr else 0:.4f}")
