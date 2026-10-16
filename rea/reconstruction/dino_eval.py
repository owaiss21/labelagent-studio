"""Detection-style comparison of my recipe vs the app: greedy same-class IoU matching. Reports recall, precision, IoU, and the scores of unmatched boxes."""
import json, sys
import numpy as np, onnxruntime as ort, cv2
from tokenizers import Tokenizer
MODEL, TOKJ = sys.argv[1], sys.argv[2]; CASES = [a.split("|") for a in sys.argv[3:]]
tok = Tokenizer.from_file(TOKJ); sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"]); SPECIAL = {101, 102, 1012, 1029}
M = np.array([123.675, 116.28, 103.53], np.float32); S = np.array([58.395, 57.12, 57.375], np.float32)
def detect(path, prompt, thr=0.30):
    cap = prompt.lower().strip(); cap = cap if cap.endswith(".") else cap + "."
    enc = tok.encode(cap); ids = np.array(enc.ids, np.int64); n = len(ids)
    am = np.zeros((n, n), bool); pos = np.zeros(n, np.int64); prev = 0; phrase = np.full(n, -1); ph = 0; prev_sp = 0
    for i in np.where(np.isin(ids, list(SPECIAL)))[0]:
        if i == 0 or i == n - 1: am[i, i] = True
        else: am[prev+1:i+1, prev+1:i+1] = True; pos[prev+1:i+1] = np.arange(i - prev); phrase[prev+1:i] = ph; ph += 1
        prev = i
    names = [p.strip() for p in prompt.lower().strip().strip(".").split(".")]
    rgb = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB); H, W = rgb.shape[:2]
    x = (cv2.resize(rgb, (1200, 800), interpolation=cv2.INTER_LINEAR).astype(np.float32) - M) / S
    lg, bx = sess.run(None, {"img": x.transpose(2, 0, 1)[None].astype(np.float32), "input_ids": ids[None], "attention_mask": np.ones((1, n), bool),
        "token_type_ids": np.zeros((1, n), np.int64), "position_ids": pos[None], "text_token_mask": am[None]})
    sig = 1 / (1 + np.exp(-lg[0])); k = np.where(sig.max(1) > thr)[0]; out = []
    for q in k:
        t = int(sig[q].argmax()); cls = names[phrase[t]] if 0 <= phrase[t] < len(names) else "?"
        b = bx[0][q]; xy = np.trunc(np.array([b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2]) * [W, H, W, H])
        xy[[0, 2]] = np.clip(xy[[0, 2]], 0, W - 1); xy[[1, 3]] = np.clip(xy[[1, 3]], 0, H - 1); out.append((cls, float(sig[q].max()), xy))
    return out
def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i / u if u > 0 else 0
tot = dict(app=0, mine=0, matched=0); ious = []
for path, prompt, orc in CASES:
    app = [(s["label"], s["score"], np.array([s["points"][0][0], s["points"][0][1], s["points"][2][0], s["points"][2][1]])) for s in json.load(open(orc))["shapes"]]
    mine = detect(path, prompt); used = set(); matched = []; miss = []
    for c, sc, bb in sorted(app, key=lambda r: -r[1]):
        best = max(((iou(bb, m[2]), j) for j, m in enumerate(mine) if j not in used and m[0] == c), default=(0, -1))
        if best[0] >= 0.5: used.add(best[1]); matched.append(best[0])
        else: miss.append((c, round(sc, 3)))
    extra = [(m[0], round(m[1], 3)) for j, m in enumerate(mine) if j not in used]
    tot["app"] += len(app); tot["mine"] += len(mine); tot["matched"] += len(matched); ious += matched
    print(f"{path.split('/')[-1]:18s} app={len(app):2d} mine={len(mine):2d} matched={len(matched):2d} meanIoU={np.mean(matched) if matched else 0:.3f}  app-only={miss}  mine-only={extra}")
print(f"TOTAL recall={tot['matched']}/{tot['app']}  precision={tot['matched']}/{tot['mine']}  meanIoU={np.mean(ious):.3f}  minIoU={min(ious):.3f}")
