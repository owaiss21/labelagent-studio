"""Sweep normalization constants and token-sequence variants; metric = score error vs the app on matched boxes (image 139)."""
import json, sys, itertools
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ, IMG, PROMPT, ORC = sys.argv[1:6]
tok = Tokenizer.from_file(TOKJ); sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"]); SPECIAL = {101, 102, 1012, 1029}
rgb = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
R = cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32)
o = json.load(open(ORC))["shapes"]
ob = np.array([[s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]] for s in o]); osc = np.array([s["score"] for s in o])
def text(cap, keep_special=True):
    ids = np.array(tok.encode(cap).ids, np.int64)
    if not keep_special: ids = ids[(ids != 101) & (ids != 102)]
    n = len(ids); am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
        prev = i
    return ids, am, pos
def run(norm, cap, tt1=False, keep=True):
    a = norm(R)
    ids, am, pos = text(cap, keep); n = len(ids)
    lg, bx = sess.run(None, {"img": a.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids[None], "attention_mask": np.ones((1, n), bool),
        "token_type_ids": (np.ones if tt1 else np.zeros)((1, n), np.int64), "position_ids": pos[None], "text_token_mask": am[None]})
    sig = 1 / (1 + np.exp(-lg[0])); k = sig.max(1) > 0.30; b = bx[0][k]; sc = sig[k].max(1)
    xy = np.trunc(np.stack([b[:,0]-b[:,2]/2, b[:,1]-b[:,3]/2, b[:,0]+b[:,2]/2, b[:,1]+b[:,3]/2], 1) * [W, H, W, H])
    xy[:, [0, 2]] = np.clip(xy[:, [0, 2]], 0, W - 1); xy[:, [1, 3]] = np.clip(xy[:, [1, 3]], 0, H - 1)
    ex = 0; se = []; we = []
    for bb, s in zip(ob, osc):
        if len(xy) == 0: continue
        d = np.abs(xy - bb).max(1); j = d.argmin(); we.append(d[j]); ex += int(d[j] == 0); se.append(abs(sc[j] - s))
    return len(xy), ex, np.mean(we) if we else 99, np.mean(se) if se else 9
M = np.array([123.675, 116.28, 103.53], np.float32); S = np.array([58.395, 57.12, 57.375], np.float32)
norms = {"imagenet": lambda x: (x - M) / S,
         "int_trunc": lambda x: (x - np.floor(M)) / np.floor(S),
         "int_round": lambda x: (x - np.round(M)) / np.round(S),
         "half": lambda x: (x / 255 - 0.5) / 0.5,
         "mean_only": lambda x: (x - M) / 255,
         "imagenet_noS": lambda x: (x - M),
         "div255_only": lambda x: x / 255,
         "bgr_mean_on_rgb": lambda x: (x - M[::-1]) / S[::-1],
         "rgb_to_bgr_imagenet": lambda x: ((x - M) / S)[:, :, ::-1],
         "scale_1_over_std": lambda x: (x / 255 - M / 255) * (1 / (S / 255)),
         }
caps = {"normal": PROMPT.lower().strip() + ".", "nodot": PROMPT.lower().strip(), "spaced_nodot": " . ".join(PROMPT.lower().split("."))}
rows = []
for nn, f in norms.items():
    rows.append((nn, "normal", False) + run(f, caps["normal"]))
for cn, c in caps.items():
    if cn != "normal": rows.append(("imagenet", cn, False) + run(norms["imagenet"], c))
rows.append(("imagenet", "normal", True) + run(norms["imagenet"], caps["normal"], tt1=True))
rows.append(("imagenet", "normal_nospecial", False) + run(norms["imagenet"], caps["normal"], keep=False))
rows.sort(key=lambda r: r[-1])
for r in rows: print(f"norm={r[0]:20s} text={r[1]:16s} tt1={r[2]!s:5s} boxes={r[3]:2d}/{len(ob)} exact={r[4]} meanWorstErr={r[5]:.2f}px meanScoreErr={r[6]:.4f}")
