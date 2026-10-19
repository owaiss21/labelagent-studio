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
