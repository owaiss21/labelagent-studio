# 08 - Replication of the recovered text-to-box recipe

> Correction: the exact-coordinate yardstick used here was misleading. See finding 09: with class-aware IoU matching the same recipe scores 20/21 boxes, mean IoU 0.995.

Method: the recipe from finding 07 (RGB, squash to 1200x800 with OpenCV bilinear, ImageNet norm, BERT-uncased text masks, sigmoid, max-token > threshold, truncate to integer pixels) was fixed in advance and run on four images, scored against boxes the real app saved for the same image/prompt/threshold (0.30). Script: `rea/reconstruction/dino_replicate.py`. Oracles: `rea/evidence/oracle-*.json` (+ `139-tvpersonchair.json`).

| Image (size) | Prompt | App boxes | Mine | Exact | Mean worst-coord err | Max err | Mean score err |
|---|---|---|---|---|---|---|---|
| 139 (640x426) | person.chair.tv | 10 | 9 | 5 | 2.20 px | 18 px* | 0.035 |
| 285 (586x640) | person.bear.tree | 1 | 1 | **1** | 0.00 px | 0 px | 0.009 |
| 632 (640x483) | bed.pillow.lamp.window | 5 | 6 | 3 | 0.40 px | 1 px | 0.016 |
| 39769 (640x480) | cat.remote.couch | 5 | 5 | 4 | 0.20 px | 1 px | 0.006 |

\* image 139 is the crowded case (many overlapping chairs near the 0.30 threshold): the 18 px max comes from the one app box my run does not produce, so its nearest match is a different box.

## Reading (confidence: high that the recipe is right; medium on exact parity)
- On three of four images every matched box is within **1 px** of the app's, and many are identical. Portrait and landscape both work, so squash-to-1200x800 is correct (not letterbox).
- Differences are (a) 1 px edge flips, (b) borderline boxes whose score sits within ~0.01 of 0.30 appearing in one run and not the other (632: I have one extra; 139: I miss one). Scores differ by 0.006-0.035 from the app's, consistent with the app feeding the int8 model slightly different pixel values than my OpenCV-based path.
- No NMS needed to explain the app's output: all app boxes appear in mine without suppression.

## Not yet known
- Source of the tiny pixel difference (decode path, float handling, resize implementation).
- Behavior for other thresholds, empty prompts, long prompts (>256 tokens), many classes.
- Ordering of shapes in the saved file relative to the model's query order (mine is query order; the app's order looked the same in finding 06 but is not yet verified).

## Rebuild implication
Good enough to ship as the reconstruction target: **same boxes within 1-2 px, borderline scores may differ**. Define the Rust port's test as "box IoU >= 0.95 against the app's saved output on the probe set".
