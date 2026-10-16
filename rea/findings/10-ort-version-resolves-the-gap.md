# 10 - ONNX Runtime version resolves the score gap (Tier 2)

Tier: **Tier 2 (binary analysis)** for the cause; **Tier 1 methods** (app output as oracle) for the verification.

## Cause found (confidence: high)
- The app's bundled native ONNX Runtime library (`onnxruntime_pybind11_state*.so`, from the CPU release build, SHA-256 `2377ce1c968f274da1e694680ea8dc19fdc619bd61c192d8b2dff3362710ec4e`) contains the version string **`1.31.0`**. The bundled `numpy` is 2.5.4 and `onnx` 1.23.2 (dist-info names).
- Finding 09's sweep over ORT 1.18-1.23 could not reach it: the analysis server runs Python 3.10, and pip offers only versions up to 1.23.2 there. A Python 3.12 container (`python:3.12-slim`) can install `onnxruntime==1.31.0`.
- Tier 1 had concluded the model is numerically chaotic and the app gap is unfixable by guessing. The chaos is real (finding 09), but the specific gap was a **library version mismatch**, not mysterious preprocessing.

## Verification (the app's own saved output as oracle)
Same recipe as finding 07, run under ORT 1.31.0 (CPU provider) in a Python 3.12 container:

| Image | Prompt | App boxes | Mine | Exact boxes | Mean score error |
|---|---|---|---|---|---|
| 139 crowded | person.chair.tv | 10 | 10 | **10/10** | 0.0000 |
| 285 bear | person.bear.tree | 1 | 1 | 1/1 | 0.0000 |
| 632 bedroom | bed.pillow.lamp.window | 5 | 5 | 4/5 (see rounding) | 0.0000 |
| 39769 cats | cat.remote.couch | 5 | 5 | 5/5 | 0.0000 |

Every score matches the app's to 4 decimals and in the app's own order (model query order), on all 21 boxes. So the preprocessing, text handling and thresholding from Tier 1 are right.

## Rounding rule (settled from raw floats, `dino_round.py`)
Raw corners vs the app's saved corners: `-1.048 -> -1.0`, `0.303 -> 0.0`, `639.7 -> 639.0`, `273.361 -> 273.0`. So coordinates are **truncated toward zero and NOT clamped** to the image (a slightly negative coordinate stays `-1`). My earlier clamp (finding 07) was wrong; it caused the single 1 px miss on image 632.

## Final text-to-box recipe (Tier 1 recipe + Tier 2 corrections)
1. RGB, resize to **1200x800** with OpenCV bilinear (squash).
2. `(x - [123.675,116.28,103.53]) / [58.395,57.12,57.375]` in float32, CHW.
3. Caption: lowercase, strip, ensure trailing `.`; BERT-uncased WordPiece; per-phrase block-diagonal `text_token_mask`, position ids restart per phrase.
4. ORT 1.31.0, CPU provider, default session options.
5. `sigmoid`, keep query if max token score > 0.30 (min kept score seen 0.3009).
6. Box `cx,cy,w,h` x image size to corners; **truncate toward zero, no clamp**.
7. No NMS; output in model query order.

## Notes on tooling (honest status)
- REA `inspect-artifact` on the ELF returned a single node (no embedded-archive awareness) and suggested binding a native provider. REA's `search`/analysis tools need Ghidra, Hopper or IDA, none configured yet; its ELF-layout provider is Linux-x64-only. The version string was read with `strings` on the extracted library; REA evidence for the library is in `rea/tier2/01-inspect-ort-lib.json`. Wiring a REA provider is the next step.
