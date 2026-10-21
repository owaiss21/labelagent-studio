"""LabelAgent: one sentence + a folder of raw images -> reviewed labels -> YOLO dataset -> trained model -> report.

usage: labelagent.py "<sentence>" <images_dir> <out_dir>
Environment (all optional):
  LABEL_HOME      directory with the built `labelcli`, models and runtime pieces (default ~/r3a)
  LABEL_YOLO_MODEL  detector to train, any ultralytics weights name (default yolo11n.pt)
  LABEL_EPOCHS      training epochs (default 60)
"""
import json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HOME = Path(os.environ.get("LABEL_HOME", Path.home() / "r3a"))
WORK = HOME / "work"
LABELCLI = HOME / "rust/target/release/labelcli"
ORT_GPU = HOME / "ortgpu13"
VLM_DIR = WORK / "qwen25vl7b"
HERE = Path(__file__).resolve().parent

sentence, images, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
log = []


def step(name, t0):
    dt = time.time() - t0
    log.append((name, dt))
    print(f"[{dt:6.1f}s] {name}", flush=True)


# 1. Plan: sentence -> classes, each with a detector phrase and a yes/no check for crops -----------------
def plan(sentence):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(VLM_DIR)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(VLM_DIR, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    prompt = """You configure an image auto-labeling tool. Turn the request into JSON only, no prose.
Format: {"classes": [{"name": short snake_case label, "detect": short noun phrase for an open-vocabulary object detector, "verify": a yes/no question about a cropped image of one detection, "complement_of": null, or the name of the class this one is the exact opposite of}]}
Rules:
- One class per thing the user wants labeled or flagged.
- When the thing must be PRESENT, the detect phrase names that thing itself.
- When the user wants to flag something ABSENT, the detect phrase names the object that should carry it, and the verify question is true only when the item is missing.
- Box the smallest object that shows the answer: for worn items name the body part that carries them (head, hand, foot), never the whole person.
- A class that flags absence sets complement_of to its positive class; its verify question is then unused.
- Several classes may share a detect phrase; the verify question tells them apart.
Example request: Mark every dog on a leash and flag dogs without one.
Example answer: {"classes": [{"name": "leashed_dog", "detect": "dog", "verify": "Is this dog on a leash?", "complement_of": null}, {"name": "unleashed_dog", "detect": "dog", "verify": "Is this dog without any leash?", "complement_of": "leashed_dog"}]}
Example request: Label every cyclist's helmet and flag cyclists who ride without one.
Example answer: {"classes": [{"name": "helmet", "detect": "head", "verify": "Is this head wearing a helmet?", "complement_of": null}, {"name": "no_helmet", "detect": "head", "verify": "Is this a bare head with no helmet?", "complement_of": "helmet"}]}
Example request: Label gloves on hands and flag bare hands.
Example answer: {"classes": [{"name": "gloved_hand", "detect": "hand", "verify": "Is this hand wearing a glove?", "complement_of": null}, {"name": "bare_hand", "detect": "hand", "verify": "Is this hand bare, with no glove?", "complement_of": "gloved_hand"}]}
Request: """ + sentence
    msg = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], return_tensors="pt").to("cuda")
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    reply = proc.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
    del model
    torch.cuda.empty_cache()
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(m.group(0))["classes"], reply
    except (AttributeError, KeyError, ValueError):
        sys.exit("The planner did not return usable JSON. Rephrase the request. Raw reply:\n" + reply)


t0 = time.time()
classes, raw_plan = plan(sentence)
(out / "plan.json").write_text(json.dumps({"sentence": sentence, "classes": classes, "raw": raw_plan}, indent=2))
step("plan", t0)
print(json.dumps(classes, indent=2))

# 2. Detect (+ later segment) with the Rust pipeline on the GPU ------------------------------------------
phrases = [c["detect"].lower().strip(" .") for c in classes]
uniq = list(dict.fromkeys(phrases))
(out / "phrases.txt").write_text("\n".join(uniq) + "\n")
env = dict(os.environ)
capi = ORT_GPU / "onnxruntime/capi"
env["ORT_DYLIB_PATH"] = str(capi / "libonnxruntime.so.1.31.0")
env["LD_LIBRARY_PATH"] = ":".join([str(ORT_GPU / "nvidia/cu13/lib"), str(ORT_GPU / "nvidia/cudnn/lib"), str(capi)])
env["LABEL_EP"] = "cuda"
t0 = time.time()
det_dir = out / "detect"
shutil.rmtree(det_dir, ignore_errors=True)
r = subprocess.run(
    [str(LABELCLI), "label-folder", str(WORK / "groundingdino_fp32.onnx"), str(WORK / "tokenizer.json"), "-", "-",
     str(images), ".".join(uniq), str(out / "phrases.txt"), str(det_dir), os.environ.get("LABEL_DETECT_THRESHOLD", "0.05")],
    env=env, capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr[-2000:])
summary = json.loads(r.stdout.strip().splitlines()[-1])
# one candidate per (box, class): a box found for a phrase is checked against every class that uses that phrase
cands = out / "cands"
shutil.rmtree(cands, ignore_errors=True)
cands.mkdir()
n_cand = 0
NMS_IOU = float(os.environ.get("LABEL_NMS_IOU", "0.5"))


def box_iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


for f in (det_dir / "annotations").glob("*.json"):
    ann = json.loads(f.read_text())
    W, H = ann["imageWidth"], ann["imageHeight"]
    found = []
    for sh in ann["shapes"]:
        xs = [p[0] for p in sh["points"]]; ys = [p[1] for p in sh["points"]]
        found.append((sh["label"].lower().strip(" ."), sh["score"] or 0.0, [min(xs), min(ys), max(xs), max(ys)]))
    found.sort(key=lambda t: -t[1])
    kept_boxes = []
    for ph, sc, b in found:
        if all(not (ph == k[0] and box_iou(b, k[2]) > NMS_IOU) for k in kept_boxes):
            kept_boxes.append((ph, sc, b))
    lines = []
    for ph, sc, b in kept_boxes:
        xc, yc, bw, bh = (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H, (b[2] - b[0]) / W, (b[3] - b[1]) / H
        for ci, cph in enumerate(phrases):
            if cph == ph:
                lines.append(f"{ci} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                n_cand += 1
    (cands / (f.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
(out / "classes.txt").write_text("\n".join(c["name"] for c in classes) + "\n")
step(f"detect ({summary['images']} images, {n_cand} candidate boxes)", t0)

# 3. Review every candidate crop with the vision-language model -----------------------------------------
t0 = time.time()
(out / "questions.json").write_text(json.dumps({c["name"]: c["verify"] for c in classes}))
env2 = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "ORT_DYLIB_PATH", "LABEL_EP")}
r = subprocess.run([sys.executable, str(HERE / "review.py"), str(images), str(cands), str(out / "classes.txt"),
                    str(out / "questions.json"), str(out / "review.json"), str(VLM_DIR)], env=env2, capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr[-2000:])
# objectness gate: is the crop one tight, complete instance of the detector phrase?
obj_cands = out / "cands_obj"
shutil.rmtree(obj_cands, ignore_errors=True)
obj_cands.mkdir()
for f in cands.glob("*.txt"):
    seen, lines = set(), []
    for line in f.read_text().splitlines():
        if line.strip():
            c, rest = line.split(" ", 1)
            key = (uniq.index(phrases[int(c)]), rest)
            if key not in seen:
                seen.add(key)
                lines.append(f"{key[0]} {rest}")
    (obj_cands / f.name).write_text("\n".join(lines) + ("\n" if lines else ""))
(out / "classes_obj.txt").write_text("\n".join(uniq) + "\n")
(out / "questions_obj.json").write_text(json.dumps({ph: f"Is this a tight crop of exactly one {ph}, with the whole {ph} visible?" for ph in uniq}))
r = subprocess.run([sys.executable, str(HERE / "review.py"), str(images), str(obj_cands), str(out / "classes_obj.txt"),
                    str(out / "questions_obj.json"), str(out / "review_obj.json"), str(VLM_DIR)], env=env2, capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr[-2000:])
step("review", t0)

# 4. Keep confirmed boxes and write the YOLO dataset ------------------------------------------------------
THRESH = float(os.environ.get("LABEL_CLASS_THRESHOLD", "0.7"))
OBJ_MIN = float(os.environ.get("LABEL_OBJECT_THRESHOLD", "0.2"))
SUPPRESS_IOU = float(os.environ.get("LABEL_SUPPRESS_IOU", "0.3"))
SUPPRESS_CONT = float(os.environ.get("LABEL_SUPPRESS_CONTAINMENT", "0.6"))
review = json.loads((out / "review.json").read_text())
review_obj = json.loads((out / "review_obj.json").read_text())
ds = out / "dataset"
shutil.rmtree(ds, ignore_errors=True)
(ds / "images").mkdir(parents=True)
(ds / "labels").mkdir(parents=True)
names_idx = {c["name"]: i for i, c in enumerate(classes)}
positive = {names_idx[c["complement_of"]] for c in classes if c.get("complement_of") in names_idx}
kept = [0] * len(classes)
total = [0] * len(classes)
for img in sorted(images.iterdir()):
    if img.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        continue
    shutil.copy(img, ds / "images" / img.name)
    lines = []
    picked = []
    boxes = review.get(img.stem, [])
    pos = {(round(xc, 5), round(yc, 5), round(w, 5), round(h, 5)): p for c, xc, yc, w, h, p in boxes if c in positive}
    objp = {(c, round(xc, 5), round(yc, 5), round(w, 5), round(h, 5)): p for c, xc, yc, w, h, p in review_obj.get(img.stem, [])}
    for c, xc, yc, w, h, p in boxes:
        if classes[c].get("complement_of") in names_idx:
            p = 1 - pos.get((round(xc, 5), round(yc, 5), round(w, 5), round(h, 5)), 1.0)
        p_obj = objp.get((uniq.index(phrases[c]), round(xc, 5), round(yc, 5), round(w, 5), round(h, 5)), 1.0)
        total[c] += 1
        if p >= THRESH and p_obj >= OBJ_MIN:
            picked.append((c, xc, yc, w, h, p * p_obj))
    # drop same-class duplicates: keep the best-scoring box, suppress boxes that overlap it or sit mostly inside it
    chosen = []
    for c, xc, yc, w, h, s in sorted(picked, key=lambda t: -t[5]):
        b = (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)
        dup = False
        for kc, kb in chosen:
            if kc != c:
                continue
            iw = max(0.0, min(b[2], kb[2]) - max(b[0], kb[0])); ih = max(0.0, min(b[3], kb[3]) - max(b[1], kb[1])); inter = iw * ih
            area_a = (b[2] - b[0]) * (b[3] - b[1]); area_b = (kb[2] - kb[0]) * (kb[3] - kb[1])
            if inter / max(1e-9, area_a + area_b - inter) > SUPPRESS_IOU or inter / max(1e-9, min(area_a, area_b)) > SUPPRESS_CONT:
                dup = True
                break
        if not dup:
            chosen.append((c, b))
            kept[c] += 1
            lines.append(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    (ds / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
names = "".join(f"  {i}: {c['name']}\n" for i, c in enumerate(classes))
(ds / "dataset.yaml").write_text(f"path: {ds.resolve()}\ntrain: images\nval: images\nnames:\n{names}")
step("export dataset " + ", ".join(f"{c['name']} {k}/{t}" for c, k, t in zip(classes, kept, total)), time.time())

# 5. Train a small YOLO on the reviewed labels ------------------------------------------------------------
t0 = time.time()
yolo = Path(sys.executable).parent / "yolo"
if not yolo.exists():
    yolo = shutil.which("yolo") or sys.exit("ultralytics is needed for training: pip install ultralytics")
r = subprocess.run([str(yolo), "detect", "train", f"data={ds / 'dataset.yaml'}", f"model={os.environ.get('LABEL_YOLO_MODEL', 'yolo11n.pt')}",
                    "imgsz=416", f"epochs={os.environ.get('LABEL_EPOCHS', '60')}",
                    "batch=32", "device=0", f"project={(out / 'runs').resolve()}", "name=train", "exist_ok=True", "plots=False", "verbose=False"],
                   env=env2, capture_output=True, text=True)
if r.returncode:
    sys.exit(r.stderr[-2000:])
step("train", t0)

(out / "summary.json").write_text(json.dumps({
    "sentence": sentence, "classes": classes, "kept": kept, "candidates": total,
    "timings": [{"step": n, "seconds": round(s, 1)} for n, s in log],
    "weights": str(out / "runs/train/weights/best.pt")}, indent=2))
# 6. Report -----------------------------------------------------------------------------------------------
NL = "\n"
rows = NL.join(f"| {c['name']} | {c['detect']} | {c['verify']} | {t} | {k} |" for c, k, t in zip(classes, kept, total))
times = NL.join(f"| {n} | {s:.1f} |" for n, s in log)
report = f"""# LabelAgent report

Request: {sentence}

Images: {len(list((ds / 'images').iterdir()))}

| class | detector phrase | check | candidates | kept |
|---|---|---|---|---|
{rows}

Absence classes score 1 - P(yes) of their positive class.

| step | seconds |
|---|---|
{times}

Dataset: {ds}
Weights: {out / 'runs/train/weights/best.pt'}
"""
(out / "report.md").write_text(report)
print("done:", out / "summary.json", out / "report.md")
