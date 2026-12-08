# LabelAgent

A lightweight desktop labelling tool and an agent that does the whole labelling job from one sentence.

1. **Label Studio** (`rust/`, Rust): browse a folder of images, draw boxes, polygons, rotated boxes and pose keypoints, click an object to segment it with SAM 2, auto-label a whole folder from a text phrase (open-vocabulary detection), pick the model size and CPU or GPU, and save YOLO (detect, seg, OBB, pose), DOTA and COCO. It was rebuilt from observing the behaviour of an existing open-source labeller (X-AnyLabeling 4.1.3) from the outside: see [rea/findings](rea/findings/) for what was measured and how closely the Rust build matches.
2. **LabelAgent** (`agent/`, Python): give it a folder of raw images and a sentence. It plans the classes, detects, has a vision-language model check every box, exports a YOLO dataset, trains a small detector and writes a report.

**How the Rust app was built.** I don't write Rust. The Rust build was made with REA, a reverse-engineering MCP server: it ran X-AnyLabeling as a black box, recorded how it behaves (screens, model inputs and outputs, export files) and rebuilt that behaviour in Rust. Everything it measured is in [rea/](rea/), so you can check how close the rebuild gets.

Demo: [demo/video/labelstudio-demo.mp4](demo/video/labelstudio-demo.mp4) (142 s: auto-label 200 images, smart select, keypoints, rotated boxes and polygons, then the agent end to end).

## Numbers

Rust build against the reference app: program size about 34 MB vs 445 MB, about 35% less RAM, same CPU latency (same ONNX Runtime and weights). On an RTX 4090 a pipelined folder run labels about 5.5 images per second.

Agent on 200 raw PPE images (hard hats and bare heads), one command, about 4.5 minutes on an RTX 4090 including training. The trained detector scores mAP50 0.57 (0.62 at IoU 0.3) on 500 held-out images against the dataset's human labels. Full tables: [demo/RESULTS.md](demo/RESULTS.md).

## Run it

Needs an NVIDIA GPU for the fast path (CPU works, slower), the ONNX models (downloaded from their original publishers, not bundled) and Python with `torch`, `transformers` and `ultralytics`.

```
cd rust && cargo build --release          # labelcli (batch) and labelgui (desktop app)
LABEL_HOME=~/r3a rust/target/release/labelgui /path/to/images
python agent/labelagent.py "Label every worker's hard hat, and flag anyone who is not wearing one." /path/to/images out_dir
```

The agent can also be started from the GUI ("Agent" row at the top).

The detector the agent trains is selectable: `LABEL_YOLO_MODEL=yolo11s.pt LABEL_EPOCHS=100 python agent/labelagent.py ...` (default `yolo11n.pt`, 60 epochs). Unit tests: `cd rust && cargo test`.

## Tools and shortcuts

V select, B box, R rotated box, P polygon, S smart select (click to add a point, right-click to exclude one, drag for a box, Enter keeps the mask, R keeps it as a rotated box), K pose keypoints (click each joint in order, right-click for hidden, N skips), H pan, 1 to 9 pick a class, O converts the selection between box, rotated box and polygon, Delete removes, Ctrl+Z undoes, Ctrl+S saves. Saving writes `labels_saved/` with `yolo`, `yolo_seg`, `yolo_obb`, `yolo_pose`, `dota`, `annotations` (JSON) and `coco.json`.

## Roadmap

Video, OCR, automatic pose, custom skeletons and VOC export are not built yet. See [PLAN.md](PLAN.md).

## License

Apache-2.0. Model weights are not included and keep their own licences. YOLO training uses the AGPL `ultralytics` package as an optional external trainer.
