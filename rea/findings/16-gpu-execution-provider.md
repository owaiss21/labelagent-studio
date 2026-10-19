# 16 - GPU execution provider (CUDA) in the Rust build

Tier: measurement. Same Rust `labelcli ground` command, same models, same image (139, 10 objects). Analysis server, RTX 4090 (otherwise idle), ONNX Runtime 1.31.0 GPU build. CPU rows are from the shared 16-core host. Switch: `LABEL_EP=cuda` selects the CUDA provider, anything else stays on CPU.

## Result
| Variant | Provider | Detect | Segment (10 objects) | Model load |
|---|---|---|---|---|
| SAM 2.1 Large | CPU | 4.1 s | 5.4 s | 7.0 s |
| SAM 2.1 Large | **CUDA** | **1.9-2.1 s** | **0.26 s** | 10.8 s |
| SAM 2.1 Tiny | CPU | 4.1 s | 1.4 s | 6.3 s |
| SAM 2.1 Tiny | **CUDA** | 2.1-2.2 s | **0.27 s** | 10.2 s |

- Segmentation with the Large encoder is **~20x faster** on the GPU (5.4 s -> 0.26 s), so the big model costs no more than the tiny one there. On the GPU the Large model is the right choice; the smaller variants matter for CPU-only machines (finding 15).
- Detection roughly halves (4.1 -> 2.0 s). Much of the rest is not inference: image decode, resize, tokenization and the int8 detector's CPU-side work.
- Model load is a few seconds slower on GPU (kernel/provider setup, one-time).
- Per image on GPU, the full pipeline is about 2.3 s, versus about 9.5 s on CPU (Large).

## Quality check
Large model on the GPU against the app's masks: matched objects score polygon raster IoU 0.96-1.00 (8 / 10 at >= 0.95 against 9 / 10 on CPU). Two borderline chairs shifted because the detector is numerically chaotic (finding 9): box scores near the threshold change with GPU arithmetic, so a different box gets picked for those two. The mask quality for a given box is unchanged.

## Setup lessons (for the footprint story)
- ORT 1.31's GPU build needs the **CUDA 13** runtime libraries (`libcudart.so.13`, `libcublas.so.13`, cuDNN) and a driver that supports it (580.x here). With CUDA 12 libraries the CUDA provider silently fell back to CPU and showed no speedup. Silent fallback means a speed run must always confirm the GPU path actually loaded.
- The GPU runtime plus CUDA libraries take 2.4 GB on disk, against 29 MB for the CPU runtime. A distributable app should ship the CPU runtime and download the GPU pack only when a supported GPU is found.
- Rust side: the `ort` crate needed its `cuda` feature; the library is still found through `ORT_DYLIB_PATH` at run time.

## Not measured yet
Batching detector/segmenter calls across images, fp16, TensorRT, DirectML, the 4 GB laptop GPU (needs a build there), and a quiet CPU host.
