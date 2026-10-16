# 14 - Profile: reference app vs the Rust build (CPU baseline)

Tier: measurement. Machine: analysis server (16 logical cores shared with other users, ONNX Runtime 1.31.0 CPU provider, no GPU used). Same images, same prompts, same model files. Scripts: `rea/harness/time_app.sh` (app, wall clock from clicking Send to the annotation file being rewritten), `/usr/bin/time -v` around `labelcli` (Rust). Single runs; treat as ~10% noise.

## Footprint
| | Reference app (Linux CPU build) | Rust build |
|---|---|---|
| Program size | 445 MB single file (CUDA12 build 701 MB) | **4.5 MB** `labelcli` + 29 MB ONNX Runtime library = **~34 MB** |
| Model weights (same files) | detector int8 172 MB, SAM 2.1 large 889 MB + 20 MB decoder (~1.1 GB) | same (weights are the bulk; shrinking them is the next lever) |

## Memory (peak resident)
| Scenario | Reference app | Rust build |
|---|---|---|
| Detector only | not separately measured | **1.55 GB** |
| Detector + SAM 2.1 large (`ground`) | **~6.0 GB** after running (4.8 GB right after loading) | **3.9 GB** |
Rust saves roughly 35% of peak RAM on the full pipeline (no Python/Qt runtime, no cached copies).

## Latency (CPU)
| Case | Reference app | Rust `ground` (detect + segment, models already loaded) |
|---|---|---|
| Bear image, 1 object, first time (image not yet encoded) | 11.9 s | 4.8 + 6.9 = **11.7 s** |
| Crowded image, 10 objects, repeat run | **5.2 s** (SAM image embedding already cached by the app) | 5.0 + 7.2 = 12.2 s (no cache) |
| Rust model load (cold) | - | 7.2 s (dominated by the 889 MB SAM encoder) |
| App cold start to a usable window | ~45 s on first launch (self-extracting archive) | process start is instant; model load as above |

Reading: with no cache, **compute-bound latency is the same** (as expected: same ONNX Runtime, same weights, same CPU). The app is faster on a repeated image only because it caches the SAM embedding, which does not help bulk labeling (each image is new). Rust wins are size (~13x smaller program), RAM (~35% less), and no extraction/startup cost, not raw inference speed.

## Where speed has to come from (next experiments, each checked against the oracle)
1. **Smaller SAM 2 variant** (tiny/small/base_plus instead of large): encoder cost drops by an order of magnitude; measure mask IoU loss vs the large model's masks.
2. **GPU execution provider** (CUDA/TensorRT on the 4090; DirectML or CUDA on small GPUs such as the 4 GB T2000), fp16 where output parity holds.
3. **Pipelining and batching**: overlap decode/resize/tokenize with inference across images; batch the detector; run SAM decoders concurrently.
4. **Fewer wasted passes**: encode each image once; skip segmentation when no detections; text mask/tokens computed once per prompt for the whole folder.
5. **Thread tuning** for low-core machines (the 16-thread run used ~100 s of CPU time for a 12 s wall clock).

## Caveats
- Shared server (other users' jobs); numbers are directional until rerun on a quiet machine.
- The 4 GB laptop GPU and a CPU-only low-end machine have not been measured yet (the laptop has no MSVC build tools; the Rust build currently runs on the server).
