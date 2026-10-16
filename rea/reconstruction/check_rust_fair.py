"""Fair comparison of labelcli output with the app: class-aware greedy IoU>=0.5 matching."""
import json, subprocess, sys
import numpy as np
BIN, MODEL, TOK = sys.argv[1:4]; CASES = [a.split("|") for a in sys.argv[4:]]
def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i / u if u > 0 else 0
TA = TM = TH = 0; ious = []
for img, prompt, orc in CASES:
    out = subprocess.run([BIN, "detect", MODEL, TOK, img, prompt], capture_output=True, text=True)
    mine = json.loads(out.stdout); app = [s for s in json.load(open(orc))["shapes"] if s["shape_type"] == "rectangle"]
    used = set(); hit = 0; miss = []
    for a in sorted(app, key=lambda s: -s["score"]):
        ab = [a["points"][0][0], a["points"][0][1], a["points"][2][0], a["points"][2][1]]
        best = max(((iou(ab, m["bbox"]), j) for j, m in enumerate(mine) if j not in used and m["label"] == a["label"]), default=(0, -1))
        if best[0] >= 0.5: used.add(best[1]); hit += 1; ious.append(best[0])
        else: miss.append((a["label"], round(a["score"], 3)))
    extra = [(m["label"], round(m["score"], 3)) for j, m in enumerate(mine) if j not in used]
    TA += len(app); TM += len(mine); TH += hit
    print(f"{img:18s} app={len(app):2d} mine={len(mine):2d} matched={hit:2d} app-only={miss} mine-only={extra}")
print(f"TOTAL recall={TH}/{TA} precision={TH}/{TM} meanIoU={np.mean(ious):.3f} minIoU={min(ious):.3f}")
