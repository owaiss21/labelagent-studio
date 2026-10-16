# 12 - Rust text-to-box detector: parity with the reference app

Tier: reconstruction milestone (Tier 1 recipe + Tier 2 ORT version). Code: `rust/crates/labelcore` (preprocess, text, detect), CLI `labelcli detect`. Checkers: `rea/reconstruction/check_rust.py` (exact), `check_rust_fair.py` (class-aware IoU), `check_pixels.py` (pixel parity).

## What exists
Pure-Rust pipeline except the inference engine: JPEG decode (libjpeg-turbo via `mozjpeg`), resize, normalize, BERT WordPiece tokenizer (`tokenizers`), per-phrase text mask and position ids, ONNX Runtime 1.31.0 through the `ort` crate (loaded dynamically; telemetry off), sigmoid/threshold, truncation to integer boxes. Runs on the CPU provider; builds in ~40 s; single static-ish release binary plus the ONNX Runtime shared library.

## Parity with the app (4 images, 21 boxes, same model file, same prompts)
| Metric | Result |
|---|---|
| Boxes matched (same class, IoU >= 0.5) | **20 / 21** recall, 20 / 21 precision |
| Mean IoU of matched boxes | **0.996** (min 0.967) |
| Unmatched | one pillow box at score 0.301 (app) / 0.305 (mine), i.e. right at the 0.30 threshold |
| Exact corners and scores | not bit-exact (see below) |

## Pixel parity, stage by stage
- **JPEG decode: bit-exact** with OpenCV after switching from the `image` crate's decoder (differed in ~1% of pixels, up to 3 levels) to libjpeg-turbo through `mozjpeg`.
- **Resize 640x426 -> 1200x800: NOT bit-exact.** My 11-bit fixed-point bilinear (OpenCV's generic path) differs from the app's output by 1 level in ~12% of pixels. The pip OpenCV build used by the app links Intel IPP (`ippicv` 2026.0.0), whose resize is a different routine. I searched float and integer variants (weight precision 6-15 bits, intermediate precision 0-8 bits, floor/round, pass order, final offset): the best gets 6% of pixels differing by 1, none exact. The rounding threshold of the app's resize is soft (values flip up between fractional parts 0.5 and 0.75), which implies an intermediate quantization I have not reproduced.
- Because the int8 detector amplifies tiny input differences (finding 09), this 1-level difference is enough to move scores by a few hundredths and flip borderline boxes. It does not change which objects are found or their boxes (IoU 0.996).

## Decisions / open items
- Ship the Rust path as functionally equivalent (recall/precision/IoU above), not bit-identical to the app. State this plainly.
- Optional later: reverse the IPP resize (Tier 2 target: `libippicv`'s linear 8u C3 resize; REA + Ghidra on the Linux container) to make the output bit-identical; low priority because detections already agree.
- Next: SAM2 box-to-mask-to-polygon in Rust, then YOLO/COCO export, then profiling vs the app (size, startup, RAM, latency, CPU-only).
