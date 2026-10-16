"""Under the app's ORT version, find the exact coordinate-rounding rule: print raw float corners next to the app's for every box."""
import json, sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ = sys.argv[1], sys.argv[2]; CASES = [a.split("|") for a in sys.argv[3:]]
tok = Tokenizer.from_file(TOKJ); sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"]); SPECIAL = {101, 102, 1012, 1029}
M = np.array([123.675, 116.28, 103.53], np.float32); S = np.array([58.395, 57.12, 57.375], np.float32)
for path, prompt, orc in CASES:
    cap = prompt.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
    ids = np.array(tok.encode(cap).ids, np.int64); n = len(ids); am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
        prev = i
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
    x = (cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32) - M) / S
    lg, bx = sess.run(None, {"img": x.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids[None], "attention_mask": np.ones((1, n), bool),
        "token_type_ids": np.zeros((1, n), np.int64), "position_ids": pos[None], "text_token_mask": am[None]})
    sig = 1 / (1 + np.exp(-lg[0])); k = np.where(sig.max(1) > 0.30)[0]
    shapes = json.load(open(orc))["shapes"]; print(path, "app", len(shapes), "mine", len(k))
    for q, s in zip(k, shapes):
        b = bx[0][q].astype(np.float64); raw = np.array([b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2]) * [W, H, W, H]
        o = np.array([s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]])
        flag = "" if np.all(np.trunc(raw) == o) else "   <-- trunc differs"
        print("  score %.4f/%.4f  raw=%s  app=%s%s" % (sig[q].max(), s["score"], np.round(raw, 3).tolist(), o.tolist(), flag))
