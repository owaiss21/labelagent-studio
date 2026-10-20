# LabelAgent

Reverse-engineering an open-source auto-labeling tool from its release build, then building an agent that labels a dataset from one sentence.

1. **Reverse-engineer** - map the auto-label pipeline (model loading, text prompt -> boxes -> masks, thresholds, YOLO/COCO export) as a black box, then check the reconstruction against the real app's recorded behavior (only the release binary and what it does are observed).
2. **Build** - an agent that takes a folder of images and a sentence, runs open-vocabulary detection + segmentation, self-reviews low-confidence labels, exports the dataset, trains a YOLO model, and reports mAP.

See [PLAN.md](PLAN.md) for the roadmap and ground rules.

## Status

Part 1 (observation-only reverse engineering + Rust rebuild): the text-to-box detector, SAM2 masks/polygons (Tiny to Large, selectable) and YOLO/COCO export are reproduced in Rust (`rust/`, `labelcli`) and checked against the reference app (see `rea/findings/`). Program size ~34 MB vs 445 MB, ~35% less RAM; CPU latency matches the app, and on an RTX 4090 a pipelined folder run labels about 5.5 images per second.

Part 2 (agent, `agent/`): one sentence plus a folder of raw images gives reviewed labels, a YOLO dataset, a quickly trained detector and a report. First run on 200 raw PPE images: 139 s end to end; results and caveats in `demo/RESULTS.md`.

Next: label-quality work (box-style calibration, per-class review), then the GUI with manual tools, OBB, pose, video and OCR.
