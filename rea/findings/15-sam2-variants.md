# 15 - Smaller SAM 2.1 variants: speed and RAM against mask agreement

Tier: **Tier 1 / measurement**. The four variants were fetched through the app's own model chooser (searching "hiera" lists Meta's SAM 2 / SAM 2.1 Tiny, Small, Base, Large; the download appears as `.part` files that become `.onnx`). Evidence: `rea/evidence/111-typed.png` (chooser list). The files were then run through our Rust `ground` command on the analysis server (CPU, shared, ONNX Runtime 1.31.0, single runs).

## Model sizes (encoder + decoder, as downloaded)
| Variant | Encoder | Decoder |
|---|---|---|
| Tiny | 134 MB | 20.6 MB |
| Small | 163 MB | 20.6 MB |
| Base+ | 340 MB | 20.6 MB |
| Large | 889 MB | 20.6 MB |

All variants share the same input/output signature, so the Rust segmenter runs them unchanged.

## Speed and RAM (image 139, 10 objects; detector included in RAM)
| Variant | Segment time | Model load | Peak RAM (detector + SAM) | Agreement with the large-model app masks (polygon raster IoU >= 0.95) |
|---|---|---|---|---|
| Large | 5.3 s | 8.3 s | 3.56 GB | 9 / 10 (mean 0.89, median 0.98) |
| Base+ | 2.5 s | 6.3 s | 3.05 GB | 3 / 10 (median 0.86) |
| Small | 1.5 s | 6.5 s | 2.51 GB | 3 / 10 (median 0.86) |
| Tiny | 1.35 s | 6.3 s | 2.46 GB | 3 / 10 (median 0.77) |

Segmentation is 2x (Base+) to ~4x (Small/Tiny) faster, and RAM drops by up to 1.1 GB.

## Reading the quality numbers carefully
- The reference masks come from the app running the **large** model. They are *not* ground truth, so low IoU means "differs from large", not "wrong".
- Single objects with clean borders (tv, person) stay at 0.94-0.99 with every variant. The loss is concentrated in **overlapping chairs** (0.15-0.89), where the box prompt is ambiguous and the larger model separates the object better.
- One chair (app polygon of 8 points) is the unexplained app rule from finding 11 and scores ~0 for every variant.
- To decide properly we need real ground-truth masks (a labelled set) and a downstream measure (YOLO mAP trained on each variant's labels). That is what part 2 will use.

## Decision (for now)
Keep Large as the quality reference. Offer **Small** as the low-end default (4x faster, 1.0 GB less RAM, solid on isolated objects) and **Base+** as the middle tier. Re-evaluate with a ground-truth set and with train-on-labels mAP.

## Setup note
After a server reboot the app container needed `/tmp/.X99-lock` removed before the virtual display would start.
