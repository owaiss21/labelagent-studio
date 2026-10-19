"""Split the public hard-hat set into: raw images for the agent (no labels) and a held-out scoring set (with labels).

usage: python prepare.py <hardhat_dir> <out_dir> [n_raw=200] [n_eval=500] [seed=0]
  out_dir/raw/*.png        images given to the agent
  out_dir/eval/images/*.png, out_dir/eval/labels/*.txt   held-out set with original boxes (YOLO format)
  out_dir/eval.yaml        dataset file for scoring (classes: helmet, head, person)
"""
import json, random, shutil, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
n_raw = int(sys.argv[3]) if len(sys.argv) > 3 else 200
n_eval = int(sys.argv[4]) if len(sys.argv) > 4 else 500
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
classes = ["helmet", "head", "person"]

samples = json.load(open(src / "samples.json"))["samples"]
samples.sort(key=lambda s: s["filepath"])
random.Random(seed).shuffle(samples)
raw, ev = samples[:n_raw], samples[n_raw:n_raw + n_eval]

(out / "raw").mkdir(parents=True, exist_ok=True)
(out / "eval" / "images").mkdir(parents=True, exist_ok=True)
(out / "eval" / "labels").mkdir(parents=True, exist_ok=True)

for s in raw:
    shutil.copy(src / s["filepath"], out / "raw" / Path(s["filepath"]).name)

for s in ev:
    name = Path(s["filepath"]).name
    shutil.copy(src / s["filepath"], out / "eval" / "images" / name)
    lines = []
    for d in s["ground_truth"]["detections"]:
        x, y, w, h = d["bounding_box"]
        lines.append(f"{classes.index(d['label'])} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
    (out / "eval" / "labels" / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))

(out / "eval.yaml").write_text(
    f"path: {(out / 'eval').resolve()}\ntrain: images\nval: images\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes))
)
print(f"raw={len(raw)} eval={len(ev)} seed={seed}")
