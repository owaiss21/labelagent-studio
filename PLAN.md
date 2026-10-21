# Plan

Two parts, one story: reverse-engineer an open-source auto-labeler from its release build, check ourselves against the recorded behavior of the real app, then build an agent that does the whole labeling job from one sentence.

Target: X-AnyLabeling (GPL, GitHub). Reconstruction name: **LabelAgent**.

## Ground rules

Two evidence levels, kept separate in every finding:

- **Tier 1 - black box (done first).** Only the app's boundaries: inputs and outputs, files it writes, network/downloads, GUI as a user sees it, the model files it fetches, public release metadata. No unpacking.
- **Tier 2 - binary analysis (after Tier 1, with REA).** The release binary is analyzed with REA (the official `rea-agents` package, pinned 6.5.0): packaging and the runtime libraries it bundles (versions, session setup). Used to explain and close gaps Tier 1 could not (e.g. exact numeric path), and to check Tier 1 hypotheses.

Rules:
- Every finding states its tier. Tier 1 conclusions are never silently upgraded with Tier 2 knowledge; where Tier 2 confirms or corrects Tier 1, it says so.
- Hypotheses are committed before they are checked. Commit history is the proof of order.
- `git tag rea-frozen` marks the end of observation; after it only our own code changes.
- Misses and wrong guesses are published.
- **REA install rule:** only from `github.com/morluto/rea` or the `rea-agents` npm package (fake copies circulate); pinned; installed with `--ignore-scripts`. Also used in Phase 5 on our own Rust binaries.

## Part 1 - Reverse-engineer (blind) and rebuild the GUI app

**Deliverable: a working GUI annotation app (LabelAgent Studio)** that reproduces the target's observable behavior, rebuilt only from what its boundaries reveal. The end product must be **very small and portable**: the design target is a lightweight native app, and the final form is a **Rust port**. Not a headless pipeline, not a library.

### Phases

| Phase | What | Tooling |
|-------|------|---------|
| 1 | Harness: isolated container, virtual display, input injection, screenshots, tracing | `rea/harness/` |
| 2 | Boundary observation of the target: GUI behavior, files/network, model I/O, exports | our harness only |
| 3 | Behavioral spec + reference reconstruction (any quick language) that matches the target on probe sets | boundary evidence only |
| 4 | Freeze (`rea-frozen`), then score the reconstruction against the recorded behavior | - |
| 2b | Tier 2 binary analysis of the target with REA, after Tier 1 | REA |
| 5 | Rust port: small static binary; REA audits the size, behavior and boundaries of our own output | REA |
| 6+ | Part 2 agent integrated | - |

(Phase numbers are this plan's own numbering.)

What gets observed in Phase 2, all from outside the process:

| # | Area | How it is observed |
|---|------|--------------------|
| 1 | GUI: layout, menus, panels, dialogs, shortcuts, canvas interactions, states | screenshots + scripted input in a virtual display |
| 2 | Auto-label workflow in the GUI: model picker, text prompt, thresholds, run, results | drive the UI, capture screens and saved annotations |
| 3 | Model loading: files read/downloaded, locations | filesystem + network trace outside the process |
| 4 | Model I/O, preprocessing, thresholds | hook the ONNX Runtime boundary, probe-input sweeps |
| 5 | Prompt -> boxes -> masks behavior | input/output comparison across probe sets |
| 6 | Annotation persistence + YOLO/COCO export | read files the app writes |

Method (boundary only):
1. Acquire release build into `rea/artifacts/` (gitignored). Record version + hash. Treat as opaque.
2. Run it inside an isolated container with a virtual display; drive it with synthetic input and capture screenshots.
3. Trace filesystem, network and syscalls from outside the process.
4. Hook the ONNX Runtime boundary (library interposition) for model files, tensor I/O.
5. Write findings (one per area) with confidence and evidence; build the reconstruction in `rea/reconstruction/`; iterate by side-by-side comparison with the real app.
6. **Freeze** -> tag `rea-frozen`.

### Footprint and profiling (the selling point)

Goal: same results as the target in a much smaller, faster package that runs on weak machines (no GPU, or a 4 GB laptop GPU such as the dev Quadro T2000).

Baseline (profile the real app, same images/prompts):
| Metric | How |
|---|---|
| Distribution size, install footprint | file sizes of the release binary + downloaded weights |
| Cold start to usable window; first-inference latency; steady-state latency per image | wall-clock in the harness |
| Peak RAM, peak VRAM, CPU %, threads | `docker stats` / `nvidia-smi` sampling during runs |
| Per-stage time (decode, preprocess, text encode, detector, SAM encoder, SAM decoder, polygonize, save) | stage timers in our reconstruction; app-level totals from the harness |
| Behavior on CPU-only and on 4 GB GPU | rerun both |

Ours (Rust port) is measured the same way against the same oracle outputs. Expected levers, in order of payoff: (1) model size chosen by the user (SAM2 large 1.1 GB -> tiny/small/fp16, int8 where output parity holds), (2) execution provider choice (CPU, CUDA, DirectML), (3) no Python/Qt runtime (binary size, RAM, startup), (4) avoiding redundant work (embedding cache, batching), (5) pre/post-processing in native code. Honest expectation: model compute dominates latency, so Rust mostly wins on size, startup and RAM; speed wins come from model/provider choices, each checked against the oracle for output parity.

### Rust architecture (decided)

Everything that can run native runs native, in this order of priority for the labeling goal:

| Crate | Role | Why it matters for speed |
|---|---|---|
| `labelcore` | the whole pipeline as a library | one process, no GIL, no Python/Qt startup |
| `labelcli` | folder in, labels out (YOLO/COCO/JSON), prompt on the command line; used by the agent | bulk labeling throughput |
| `labelgui` (later) | the rebuilt desktop app on top of `labelcore` | small binary, low RAM |

Inference engine: **ONNX Runtime through the `ort` crate** first. It is the same engine the app uses (1.31.0), so outputs stay identical to the oracle, and it gives CPU, CUDA, TensorRT and DirectML providers. A pure-Rust engine (candle/tract) is a later experiment only if it can run the int8 detector with the same results, which is doubtful (deformable attention, dynamic quantization ops).

Where Rust genuinely speeds up bulk labeling (beyond size/startup):
1. **Pipelining:** decode, resize, normalize, tokenize on worker threads while the accelerator runs the previous image. The app does these serially on the UI worker.
2. **Parallel image decode/resize across cores** (rayon) and SIMD resize; no Python overhead.
3. **Reusable work:** tokenize/mask once per prompt for the whole folder; cache SAM embeddings; batch the SAM decoder over all boxes of an image.
4. **Native post-processing:** mask thresholding, contour tracing and polygon simplification without NumPy/OpenCV round trips; direct writing of YOLO/COCO.
5. **No GUI in the hot loop:** the CLI path never renders, which the interactive app must.
6. **User-selectable model size and provider:** the user picks CUDA/DirectML/CPU and the SAM2 variant (Tiny / Small / Base+ / Large); fp16/int8 where parity holds.

Order of work: `labelcore` text-to-box (parity with oracle) -> SAM2 masks + polygons -> YOLO/COCO export -> `labelcli` -> profiling vs the app -> `labelgui`. Part 2's agent drives `labelcli`/`labelcore`.

### Scoring (after freeze)

Score against the recorded behavior of the real app (the oracle outputs in `rea/evidence/`): box IoU, mask IoU, export byte/semantic diff, per finding. Publish a scorecard table in `rea/SCORECARD.md`. Also record what was easy to observe and what stayed hidden.

## Part 2 - LabelAgent

Input: a folder of images + one sentence ("label every worker and flag anyone without a hard hat").
Output: labeled dataset (YOLO + COCO), review report, trained detector, mAP.

Pipeline:
1. **Intent parse** - LLM turns the sentence into a spec: target classes, attribute/flag rules (e.g. `worker`, `hard_hat`, flag = worker without overlapping hard_hat), export format.
2. **Model select** - choose detector + segmenter from a registry based on spec and available hardware.
3. **Auto-label** - Grounding DINO text-prompted boxes, SAM 2 box-prompted masks, over the whole folder. Batch, cache, resumable.
4. **Rule layer** - geometric logic for flags (box containment/overlap between classes).
5. **Self-review** - VLM checks low-confidence and rule-flagged items on cropped/overlay views; verdicts: keep / drop / relabel / re-prompt with a revised text query. Bounded retries, all decisions logged.
6. **Export** - YOLO + COCO, train/val split, dataset yaml.
7. **Train + eval** - quick YOLO (nano/small) fine-tune, report mAP50 / mAP50-95, save a run report.
8. **Report** - one summary: counts, flagged images, review stats, mAP, timings.

Design notes:
- Heavy models run on a 4090 server (24 GB); the 4 GB dev laptop only runs small tests. Keep models behind interfaces so sizes are swappable.
- Models behind thin interfaces (`Detector`, `Segmenter`, `Reviewer`) so they can be swapped and mocked in tests.
- Every stage writes to a run directory; pipeline is resumable and stage-inspectable.
- Honest metrics: report mAP on a held-out split, and where possible against a small hand-checked subset so "labels are good" is measured, not assumed.

### Layout

```
rea/            Part 1: artifacts (ignored), findings, reconstruction, scorecard
labelagent/     Part 2 package
tests/
demo/           demo images/script (small)
```

## Milestones

| M | Deliverable | Done when |
|---|-------------|-----------|
| M0 | Repo + plan | this commit |
| M1 | Release build acquired, static inventory | `rea/findings/00-inventory.md` |
| M2 | Model loading + I/O + preprocessing findings | questions 1-3 answered with evidence |
| M3 | Prompt->boxes->masks findings, thresholds | questions 4-6 answered |
| M4 | Export findings + working reconstruction | question 7, reconstruction matches build on probe set |
| M5 | Freeze + score vs recorded behavior | tag `rea-frozen`, `SCORECARD.md` |
| M6 | Agent core: parse -> label -> export | folder in, YOLO/COCO out |
| M7 | Self-review loop + flag rules | measurable label-quality gain |
| M8 | Train + mAP + report | end-to-end one command |
| M9 | Demo run (200 images, ~10 min) + post | video + write-up |

Part 2 M6 can start in parallel with Part 1 only if it is independent of the RE; it is.

## Product roadmap (the final app)

The released tool is a lightweight desktop labeller, not only a CLI. Model size (SAM2 Tiny to Large, detector precision) and execution provider (CPU or GPU) are user-selectable. No weights are bundled; they download from their original publishers.

| R | Deliverable | Status |
|---|-------------|--------|
| R1 | Desktop GUI (Rust, egui) | done: folder browser, canvas with zoom and pan, class and annotation lists, filmstrip |
| R2 | Manual tools | done: box, polygon, rotated box, keypoints, move and resize, vertex and joint editing, undo and redo |
| R3 | Interactive SAM | done: click, right-click and box prompts, mask to polygon or rotated box, model-size picker |
| R4 | Auto-label from text | done: phrase to boxes (and polygons with a segmenter) for the whole folder, plus the agent panel |
| R5 | Export | done: YOLO detect, YOLO-seg, YOLO-OBB, YOLO-Pose, DOTA, COCO with polygons and keypoints; VOC not yet |
| R6 | OBB | done: rotation handle, corner resize, conversion from boxes, polygons and masks |
| R7 | Pose / keypoints | done for manual labelling with the 17-point person skeleton; automatic pose and custom skeletons not yet |
| R8 | Video | not started: frame stepping, propagation of labels between frames |
| R9 | OCR | not started: text-region boxes plus transcription |

Label quality goal for the agent: every class near the human-label ceiling on held-out data. Work items: box-style calibration from a few corrected boxes, re-prompting with a revised phrase, per-class error sheets (`demo/diagnose.py`).

Decided: GUI toolkit egui, license Apache-2.0.

## Decisions

- Repo stays private until the post is ready.
- Compute: shared GPU server (RTX 4090, 24 GB, ~230 GB free disk, docker available, Python 3.10). Used for local VLM/LLM, Grounding DINO, SAM 2 and YOLO training. No paid API. Dev laptop (4 GB GPU) is for editing and small tests only. Server access details are not stored in the repo.
- Demo dataset: public hard-hat/PPE images, raw images only (labels ignored). Exact source and license to be recorded in `demo/README.md`.
- Commits: every small change is its own commit.
