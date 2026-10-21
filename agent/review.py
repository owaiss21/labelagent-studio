"""Crop-level review of detections with a local vision-language model.

usage: review.py <images_dir> <yolo_dir> <classes.txt> <questions.json> <out_json> [model_dir]
  classes.txt      one class per line (index = YOLO class id)
  questions.json   {"<class name>": "<yes/no question about a crop>"}
Writes out_json: {"<image stem>": [[class_id, xc, yc, w, h, p_yes], ...]} for every input box.
The caller decides which boxes to keep (threshold on p_yes).
"""
import json, os, sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

images_dir, yolo_dir, classes_file, questions_file, out_file = map(Path, sys.argv[1:6])
model_dir = sys.argv[6] if len(sys.argv) > 6 else os.environ.get("LABEL_VLM_DIR", "qwen25vl7b")
classes = [c.strip() for c in classes_file.read_text().splitlines() if c.strip()]
questions = json.loads(questions_file.read_text())
BATCH, MARGIN, MIN_SIDE = 16, 0.25, 112

processor = AutoProcessor.from_pretrained(model_dir, min_pixels=MIN_SIDE * MIN_SIDE, max_pixels=336 * 336)
processor.tokenizer.padding_side = "left"
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda").eval()
tok = processor.tokenizer
yes_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "yes")]
no_ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", "no")]


def crop(img, xc, yc, w, h):
    W, H = img.size
    bw, bh = w * W, h * H
    cx, cy = xc * W, yc * H
    half = max(bw, bh) * (1 + MARGIN) / 2
    box = (max(0, cx - half), max(0, cy - half), min(W, cx + half), min(H, cy + half))
    c = img.crop(tuple(int(round(v)) for v in box))
    s = MIN_SIDE / min(c.size)
    if s > 1:
        c = c.resize((int(c.width * s) + 1, int(c.height * s) + 1), Image.BICUBIC)
    return c


items = []  # (stem, class_id, xc, yc, w, h, crop)
for f in sorted(yolo_dir.glob("*.txt")):
    img_path = next((images_dir / (f.stem + e) for e in (".png", ".jpg", ".jpeg") if (images_dir / (f.stem + e)).exists()), None)
    if img_path is None:
        continue
    img = Image.open(img_path).convert("RGB")
    for line in f.read_text().splitlines():
        if line.strip():
            c, xc, yc, w, h = line.split()
            items.append((f.stem, int(c), float(xc), float(yc), float(w), float(h), crop(img, float(xc), float(yc), float(w), float(h))))

result = {}
with torch.no_grad():
    for i in range(0, len(items), BATCH):
        chunk = items[i:i + BATCH]
        texts = []
        for it in chunk:
            q = questions[classes[it[1]]]
            msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer with Yes or No."}]}]
            texts.append(processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        inputs = processor(text=texts, images=[it[6] for it in chunk], return_tensors="pt", padding=True).to("cuda")
        logits = model(**inputs).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        py = torch.logsumexp(lp[:, yes_ids], dim=-1)
        pn = torch.logsumexp(lp[:, no_ids], dim=-1)
        p_yes = torch.sigmoid(py - pn).tolist()
        for it, p in zip(chunk, p_yes):
            result.setdefault(it[0], []).append([it[1], it[2], it[3], it[4], it[5], round(p, 4)])
        print(f"{min(i + BATCH, len(items))}/{len(items)}", flush=True)

out_file.write_text(json.dumps(result))
print("boxes reviewed:", len(items))
