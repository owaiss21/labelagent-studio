# LabelAgent

A lightweight desktop labelling tool and an agent that does the whole labelling job from one sentence.

1. **Label Studio** (`rust/`, Rust): browse a folder of images, draw and edit boxes, auto-label from a text phrase (open-vocabulary detection, optional SAM 2 masks), pick the model size and CPU or GPU, save YOLO and JSON. It was rebuilt from observing the behaviour of an existing open-source labeller (X-AnyLabeling 4.1.3) from the outside: see [rea/findings](rea/findings/) for what was measured and how closely the Rust build matches.
2. **LabelAgent** (`agent/`, Python): give it a folder of raw images and a sentence. It plans the classes, detects, has a vision-language model check every box, exports a YOLO dataset, trains a small detector and writes a report.

Demo: [demo/video/labelstudio-demo.mp4](demo/video/labelstudio-demo.mp4) (86 s: auto-label 200 images, manual tools, then the agent end to end).

## Numbers

Rust build against the reference app: program size about 34 MB vs 445 MB, about 35% less RAM, same CPU latency (same ONNX Runtime and weights). On an RTX 4090 a pipelined folder run labels about 5.5 images per second.

Agent on 200 raw PPE images (hard hats and bare heads), one command, about 4.5 minutes on an RTX 4090 including training. The trained detector scores mAP50 0.55 (0.58 at IoU 0.3) on 500 held-out images against the dataset's human labels. Full tables, protocol and what did not work: [demo/RESULTS.md](demo/RESULTS.md).

## Run it

Needs an NVIDIA GPU for the fast path (CPU works, slower), the ONNX models (downloaded from their original publishers, not bundled) and Python with `torch`, `transformers` and `ultralytics`.

```
cd rust && cargo build --release          # labelcli (batch) and labelgui (desktop app)
LABEL_HOME=~/r3a rust/target/release/labelgui /path/to/images
python agent/labelagent.py "Label every worker's hard hat, and flag anyone who is not wearing one." /path/to/images out_dir
```

The agent can also be started from the GUI ("Agent" row at the top).

## Roadmap

OBB, pose and keypoints, video, OCR, interactive SAM prompts and more export formats are not built yet. See [PLAN.md](PLAN.md).

## License

Apache-2.0. Model weights are not included and keep their own licences. YOLO training uses the AGPL `ultralytics` package as an optional external trainer.
