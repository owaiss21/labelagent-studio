# 11 - GroundingSAM2: boxes to masks to polygons

Tier: **Tier 1** (behavior only; app's saved output as oracle, SAM2 ONNX files the app downloaded, ORT 1.31.0 from finding 10). Evidence: `rea/evidence/sam2/oracle-sam2-000000000139.json` (20 shapes: 10 rectangles + 10 polygons), screenshot `rea/evidence/sam2/50-sent.png`. Scripts: `rea/reconstruction/sam2_probe.py`, `sam2_poly.py`, `sam2_eps.py`, `sam2_eps2.py`.

## What the app produces (confidence: high)
- Choosing the model **GroundingSAM2** downloads three ONNX files (~1.1 GB total; `*sam2*` folder: Grounding DINO int8 + SAM 2.1 Large encoder 889 MB + decoder 20 MB) with the same progress UI as before.
- A run saves, per detected object, a **rectangle** (identical to the detector-only result) **followed by a polygon** with the same label and score. Order: all rectangles in detector order, then the polygons in the same order. Canvas shows both with a translucent mask fill.
- After the run the app left auto-label mode (screenshot shows `Mode: Drawing`), which broke my scripted multi-image run; only image 139 produced a valid SAM2 oracle. A label dialog also exists (label text, Group ID, linking, description, `useDifficult`, OK/Cancel, list of used labels).

## Mask recovery (prompts = the app's own rectangles, so detector noise is excluded) - confidence: high
Best candidate (rasterized app polygon vs my mask, per-object IoU, 10 objects):
- Image: RGB, **squash to 1024x1024**, `/255`, ImageNet mean/std (0.485,0.456,0.406 / 0.229,0.224,0.225). OpenCV vs PIL bilinear: indistinguishable (0.882 vs 0.884 mean).
- Box -> **two points**, scaled `x*1024/W, y*1024/H`, **labels (2, 3)** (top-left, bottom-right). Labels (3,2) and (1,1) lose clearly.
- The decoder takes **one box per call** (batching 10 prompts fails with a broadcast error), `mask_input` zeros, `has_mask_input` 0.
- Output: 3 candidate masks (256x256 logits) per box; **choose the one with the highest predicted IoU** (`idx0` 0.66, `idx1` 0.79, `idx2` 0.87, argmax 0.88 mean).
- Upsample logits to the original size (linear) and threshold at **0**.
- Result: per-object IoU **0.999, 0.993, 0.979, 0.998, 0.954, 0.983, 0.997, 0.962, 0.958** for 9 of 10 objects.

## Polygon recovery - partial
- The app keeps **one polygon per object, from the largest outer contour** (`findContours`, outer only, boundary pixels). Raster IoU between my simplified largest contour and the app's polygon: 0.96-1.00 for 9/10 objects.
- Simplification: `approxPolyDP` with `eps = 0.001 * perimeter` gives vertex counts close to the app's (e.g. 58 vs 61, 101 vs 92, 119 vs 125) but **not identical**; no single eps reproduces every count and exact vertex lists matched for 1/10. So the app's simplification differs in detail (tolerance rule or point post-processing).
- Coordinates are integers; polygon area sits slightly above my contour's area, so the app polygon is marginally outside.
- **Unexplained:** object 7 (a fragmented chair mask with 20 contours) came out in the app as a tiny 8-point polygon of area 4, while the main region (area 144) has the right mask. So the app's contour-selection/filtering rule differs from "largest" when masks fragment.

## Rebuild implications
Masks: reproduce exactly as above. Polygons: use largest outer contour + `approxPolyDP` near `0.001*perimeter`; accept ~5% vertex-count differences. Acceptance metric for polygons should be raster IoU with the app's polygon (>= 0.95), not vertex equality. The fragmentation rule is an open item (needs more oracle examples: rerun the other three images with the app held in auto-label mode).
