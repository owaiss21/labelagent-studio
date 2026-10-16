"""How sensitive are scores to tiny input changes? Compare base output with perturbed-input outputs (same model, same text)."""
import sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ, IMG, PROMPT = sys.argv[1:5]
tok = Tokenizer.from_file(TOKJ); sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"]); SPECIAL = {101, 102, 1012, 1029}
rgb = cv2.cvtColor(cv2.imread(IMG), cv2.COLOR_BGR2RGB)
R = cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32)
M = np.array([123.675, 116.28, 103.53], np.float32); S = np.array([58.395, 57.12, 57.375], np.float32)
ids = np.array(tok.encode(PROMPT.lower() + ".").ids, np.int64); n = len(ids)
am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0
for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
    if i == 0 or i == n - 1: am[i, i] = True
    else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev)
    prev = i
def logits(x):
    lg, bx = sess.run(None, {"img": x.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids[None], "attention_mask": np.ones((1, n), bool),
        "token_type_ids": np.zeros((1, n), np.int64), "position_ids": pos[None], "text_token_mask": am[None]})
    return 1 / (1 + np.exp(-lg[0])), bx[0]
base = (R - M) / S; s0, b0 = logits(base); top = np.argsort(-s0.max(1))[:15]
def cmp(name, x):
    s1, b1 = logits(x); d = np.abs(s1.max(1)[top] - s0.max(1)[top]); bd = np.abs(b1[top] - b0[top]).max()
    print(f"{name:34s} score change on top-15 queries: mean={d.mean():.4f} max={d.max():.4f}   box coord change(norm)={bd:.5f}", flush=True)
rng = np.random.default_rng(0)
cmp("rerun identical", base)
cmp("x * (1+1e-6)", base * (1 + 1e-6))
cmp("x + 1e-4 noise", base + rng.normal(0, 1e-4, base.shape))
cmp("x + 1e-3 noise", base + rng.normal(0, 1e-3, base.shape))
cmp("pixels +-0.25 level noise", (R + rng.uniform(-0.25, 0.25, R.shape) - M) / S)
cmp("pixels +-0.5 level noise", (R + rng.uniform(-0.5, 0.5, R.shape) - M) / S)
cmp("one pixel level on 1% of pixels", (R + (rng.random(R.shape) < 0.01) - M) / S)
