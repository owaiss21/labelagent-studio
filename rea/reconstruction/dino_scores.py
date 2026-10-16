"""For boxes that match the app's, show the per-token sigmoid scores next to the app's saved score."""
import json, sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ, IMG, PROMPT, ORC = sys.argv[1:6]
tok = Tokenizer.from_file(TOKJ); sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32); SPECIAL = {101, 102, 1012, 1029}
cap = PROMPT.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
enc = tok.encode(cap); ids = np.array(enc.ids, np.int64); n = len(ids); toks = enc.tokens
am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
    if i == 0 or i == n - 1: am[i, i] = True
    else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
    prev = i
rgb = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
a = (cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 - MEAN) / STD
lg, bx = sess.run(None, {"img": a.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids[None], "attention_mask": np.ones((1, n), bool),
                         "token_type_ids": np.zeros((1, n), np.int64), "position_ids": pos[None], "text_token_mask": am[None]})
sig = 1 / (1 + np.exp(-lg[0][:, :n])); b = bx[0]
xy = np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1) * [W, H, W, H]
print("tokens:", toks)
for s in json.load(open(ORC))["shapes"]:
    o = np.array([s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]])
    d = np.abs(np.trunc(xy) - o).max(1); j = int(d.argmin())
    print(f"app {s['label']:7s} {s['score']:.4f} | query {j:3d} coordErr={d[j]:.0f} maxTok={sig[j].max():.4f} | " + " ".join(f"{t}:{v:.3f}" for t, v in zip(toks, sig[j])))
