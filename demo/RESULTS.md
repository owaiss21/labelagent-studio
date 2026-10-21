# Demo results log

Setup: 200 raw images (no labels shown to the agent) -> labels -> YOLO11n (60 epochs, 416 px) -> scored on 500 held-out images with the original human boxes. RTX 4090 analysis server. mAP50 per class, from `yolo val`.

## Reference points
| Training labels | helmet mAP50 | head mAP50 | notes |
|---|---|---|---|
| Original human labels (same 200 images) | **0.858** | **0.811** | ceiling for this setup |
| Zero-shot labels, prompt `safety helmet`, thr 0.20, no review | 0.495 | 0 (not labeled) | first end-to-end run |

Cost of the zero-shot run: labelling 200 images 21 s (boxes only), training 1.7 min.

## Zero-shot label quality (box agreement with the human boxes, IoU >= 0.5)
| Prompt / threshold | helmet precision | helmet recall |
|---|---|---|
| `helmet` 0.20 | 0.41 | 0.49 |
| `safety helmet` 0.20 | 0.44 | 0.53 |
| `hard hat.head` 0.30 | 0.45 | 0.36 |
| `hard hat.bare head` 0.35 | 0.57 | 0.21 |

Bare heads (the "no hard hat" class) are essentially never found by the text prompt alone (recall <= 0.12), and the person class is rarely labeled in this dataset (a prompt for `person` gives ~950 false positives per 200 images). Part of the gap is tiny helmets in crowds and augmented (mirrored/tiled) images.

## What the agent has to close
1. Precision: review each detection (crop verification by a vision-language model) and drop wrong ones.
2. Recall/threshold: pick the threshold per class from reviewed samples instead of a fixed 0.30.
3. Heads without helmets: a rule layer (head boxes that do not overlap a helmet box) since the text prompt does not find them directly.
4. Report mAP per class next to the ceiling above.

## VLM crop review (Qwen2.5-VL-7B, yes/no on each box crop)
998 zero-shot helmet boxes reviewed in 21 s (GPU). Keeping boxes with P(yes) above a threshold:

| P(yes) threshold | kept | helmet precision | helmet recall (IoU >= 0.5) |
|---|---|---|---|
| none | 998 | 0.444 | 0.529 |
| 0.30 | 705 | 0.487 | 0.409 |
| 0.50 | 606 | 0.520 | 0.376 |
| 0.70 | 505 | 0.535 | 0.322 |
| 0.85 | 411 | 0.557 | 0.273 |

Review removes some wrong boxes but costs recall almost one-for-one, so it barely helps at IoU 0.5. The reason is below.

## Most of the "errors" are a box-convention mismatch, not missed objects
The same zero-shot labels scored at looser overlap:

| IoU needed to count as a match | helmet precision | helmet recall |
|---|---|---|
| 0.5 | 0.44 | 0.53 |
| 0.3 | **0.72** | **0.86** |
| 0.1 | 0.73 | 0.87 |

Matched helmet boxes (IoU >= 0.3, n = 769) vs the dataset's boxes: median width ratio 0.89, median height ratio 0.65, centre offset -0.14 of the box height (ours sits higher). The dataset's helmet boxes reach further down over the upper face; the text detector boxes the hat itself. Both are reasonable; they are different conventions, and a one-sentence request cannot say which one the user wants.

Consequence for the demo: report mAP at IoU 0.5 *and* at 0.3, and say why. A natural product answer is a style calibration from a handful of user-corrected boxes (not part of the no-human demo).

## Agent run: one sentence, 200 raw images

Sentence: "Label every worker's hard hat, and flag anyone who is not wearing one."

Plan (generated): `hard_hat` and `no_hard_hat`, both detect "head"; `no_hard_hat` is the complement of `hard_hat`, scored as 1 - P(yes) of the positive question (the negated question alone is answered "no" for almost every crop).

| step | seconds |
|---|---|
| plan | 7.8 |
| detect (1,118 candidates on 200 images) | 28.1 |
| VLM review | 19.6 |
| train YOLO11n, 60 epochs | 83.1 |
| total wall, one command | 139.2 |

Kept boxes: hard_hat 433/559, no_hard_hat 133/559.

AP of the trained detector on 500 held-out images against the human labels (hard_hat vs helmet, no_hard_hat vs head):

| | helmet | head | mAP |
|---|---|---|---|
| IoU 0.5 | 0.566 | 0.192 | 0.379 |
| IoU 0.3 | 0.606 | 0.203 | 0.404 |

For reference the human-label ceiling is helmet 0.858 / head 0.811, so the head class is the weak point (box convention and tiny crowd heads, see above).

## Agent run, current version (detect low, then check every box)

Same sentence and the same 200 raw images. What changed from the first run above:
- the detector runs at a low threshold (0.05) so that few objects are missed, and a non-maximum suppression pass removes duplicate boxes;
- the vision-language model checks each remaining box twice: is it one tight, complete instance of the detected object, and does it carry the item asked about;
- boxes are kept when the object check is at least 0.2 and the class check at least 0.7.

| step | seconds |
|---|---|
| plan | 8.0 |
| detect (200 images, 6,092 boxes after NMS) | 28.9 |
| VLM review (object check + class check) | 156.7 |
| train YOLO11n, 60 epochs | 82.6 |
| total, one command | about 276 |

After review, same-class duplicates are dropped: a box is removed when it overlaps a better-scoring box of the same class by IoU above 0.3, or lies mostly (above 60%) inside it.

Kept: hard_hat 499, no_hard_hat 352 (of 3,046 candidates each). Label quality of the 200 images against the human boxes at IoU 0.5: helmet precision 0.61 / recall 0.36, head precision 0.42 / recall 0.55.

AP of the trained detector on the 500 held-out images (hard_hat vs helmet, no_hard_hat vs head):

| | helmet | head | mAP |
|---|---|---|---|
| IoU 0.5 | 0.548 | 0.587 | 0.567 |
| IoU 0.3 | 0.616 | 0.615 | 0.615 |

The human-label ceiling is helmet 0.858 / head 0.811, so there is a gap left. Known contributors: the dataset's helmet boxes are drawn differently from the detector's (see above), the dataset contains many augmented, smeared or upside-down crops with boxes on them, and the VLM still accepts a few oversized crops.
