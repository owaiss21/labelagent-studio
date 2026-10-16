"""Sweep preprocessing candidates for the text->box ONNX model; score against boxes the real app saved.
Only inputs: the model file the app downloaded, the probe image, the app's saved JSON (oracle)."""
import json, sys, itertools
import numpy as np, onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

MODEL, IMG, ORACLE, TOKJ = sys.argv[1:5]
PROMPT = sys.argv[5] if len(sys.argv) > 5 else "person.chair.tv"
THR = 0.30

tok = Tokenizer.from_file(TOKJ)
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
img = Image.open(IMG).convert("RGB"); W, H = img.size
oracle = json.load(open(ORACLE))["shapes"]
ob = np.array([[s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]] for s in oracle], float)

SPECIAL = {101, 102, 1012, 1029}
def text_inputs(caption, maxlen=256):
    enc = tok.encode(caption)
    ids = np.array(enc.ids, np.int64); n = len(ids)
    sp = np.isin(ids, list(SPECIAL))
    am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64)
    prev = 0
    for i in np.where(sp)[0]:
        if i == 0 or i == n - 1:
            am[i, i] = True; pos[i] = 0
        else:
            am[prev + 1:i + 1, prev + 1:i + 1] = True
            pos[prev + 1:i + 1] = np.arange(i - prev)
        prev = i
    return ids[None], np.ones((1, n), bool), np.zeros((1, n), np.int64), pos[None], am[None]

def prep(size, mean, std, keep_aspect):
    tw, th = size
    if keep_aspect:
        s = min(tw / W, th / H); nw, nh = round(W * s), round(H * s)
        a = np.asarray(img.resize((nw, nh), Image.BILINEAR), np.float32) / 255
        a = (a - mean) / std if mean is not None else a
        canvas = np.zeros((th, tw, 3), np.float32); canvas[:nh, :nw] = a; a = canvas
    else:
        a = np.asarray(img.resize((tw, th), Image.BILINEAR), np.float32) / 255
        a = (a - mean) / std if mean is not None else a
    return a.transpose(2, 0, 1)[None].astype(np.float32)

def run(size, mean, std, keep):
    ids, am, tt, pos, tm = text_inputs(PROMPT.lower().strip().rstrip(".") + " .".replace(" ", "") if False else PROMPT.lower().strip() + ("" if PROMPT.endswith(".") else "."))
    out = sess.run(None, {"img": prep(size, mean, std, keep), "input_ids": ids, "attention_mask": am,
                          "token_type_ids": tt, "position_ids": pos, "text_token_mask": tm})
    logits, boxes = out[0][0], out[1][0]
    sig = 1 / (1 + np.exp(-logits)); keepq = sig.max(1) > THR
    b = boxes[keepq]; xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) * [W, H, W, H]
    return xyxy, sig[keepq].max(1)

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u else 0

def score(pred):
    if len(pred) == 0: return 0, 0.0
    ious = [max(iou(o, p) for p in pred) for o in ob]
    return len(pred), float(np.mean(ious))

IMN = (np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32))
cands = []
for size in [(640, 426), (800, 533), (1333, 800), (800, 1333), (1200, 800), (800, 1200), (1024, 1024), (800, 800), (1200, 1200)]:
    for norm_name, (m, s) in [("imagenet", IMN), ("none", (None, None))]:
        for keep in (False, True):
            cands.append((size, norm_name, keep, m, s))
res = []
for size, nn, keep, m, s in cands:
    try:
        xy, sc = run(size, m, s, keep)
    except Exception as e:
        print(size, nn, keep, "ERR", str(e)[:80]); continue
    n, mi = score(xy)
    res.append((mi, n, size, nn, keep)); print(f"{size} norm={nn:8s} keep_aspect={keep!s:5s} -> n={n:3d} (oracle {len(ob)}) mean_best_IoU={mi:.3f}", flush=True)
print("BEST", sorted(res, reverse=True)[:3])
