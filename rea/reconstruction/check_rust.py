"""Compare labelcli detect output with the app's saved boxes (exact corners and scores)."""
import json, subprocess, sys
BIN, MODEL, TOK = sys.argv[1:4]; CASES = [a.split("|") for a in sys.argv[4:]]
tot = ex = 0
for img, prompt, orc in CASES:
    out = subprocess.run([BIN, "detect", MODEL, TOK, img, prompt], capture_output=True, text=True)
    if out.returncode: print(img, "FAILED", out.stderr[-300:]); continue
    mine = json.loads(out.stdout); app = [s for s in json.load(open(orc))["shapes"] if s["shape_type"] == "rectangle"]
    e = 0; serr = []
    for m, a in zip(mine, app):
        pts = [a["points"][0][0], a["points"][0][1], a["points"][2][0], a["points"][2][1]]
        e += int(m["bbox"] == pts and m["label"] == a["label"]); serr.append(abs(m["score"] - a["score"]))
    tot += len(app); ex += e
    print(f"{img:20s} app={len(app):2d} mine={len(mine):2d} exact={e} maxScoreErr={max(serr) if serr else 0:.2e}")
print(f"TOTAL exact {ex}/{tot}")
