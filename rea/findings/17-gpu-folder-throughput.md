# 17 - Folder throughput on the GPU: float detector and pipelining

Tier: measurement. Rust `labelcli label-folder`, RTX 4090 (CUDA provider, ONNX Runtime 1.31.0), SAM 2.1 Large, 24 images (the 4 probe images x 6 copies), prompt `person.chair.tv.bear.bed`, boxes + polygons + YOLO + COCO written. "seconds" is the labelling loop only; wall adds ~7-10 s one-time model load.

## What was slow
After the GPU switch (finding 16) the folder still took **2.5 s per image** and pipelining did nothing (serial 72.1 s, pipelined 71.5 s). Reason: the app's detector is an int8 dynamic-quantised model (19,201 graph nodes, 325 `MatMulInteger` + 252 `DynamicQuantizeLinear`). Those operators have no CUDA kernels, so the graph bounces between CPU and GPU and the detector costs ~2 s per image whatever the GPU does. The segmenter is only 0.26 s per image.

## Fix
`rea/reconstruction/dequant_detector.py` rewrites each quantised block (`DynamicQuantizeLinear -> MatMulInteger -> Cast -> Mul -> Mul`) into a plain float `MatMul` with dequantised weights: 325 of 325 blocks converted, graph otherwise unchanged. File grows from 172 MB to 617 MB (float weights), a GPU-side trade.

| Detector | Detect time per image (GPU) |
|---|---|
| int8 (as the app ships) | 1.9-2.1 s |
| float (converted) | **0.21 s** (~10x) |

## Folder results (24 images, 78-90 objects)
| Run | Labelling loop | Per image | Images / s |
|---|---|---|---|
| int8 detector, serial | 61.1 s | 2.55 s | 0.4 |
| int8 detector, pipelined | 59.9 s | 2.50 s | 0.4 |
| **float detector, serial** | 5.7 s | 0.24 s | 4.2 |
| **float detector, pipelined (4 prep threads)** | **4.3 s** | **0.18 s** | **5.6** |

- Float + pipelining is **~14x faster** than int8 on the same GPU. Pipelining (decode/resize on worker threads overlapping inference) adds a further ~25-30% once inference is no longer the bottleneck; with 2 prep threads it is the same as with 4.
- Pipelined and serial outputs are byte-identical.
- 200 images (the demo size) would take about 40 s of labelling plus load.

## Quality note
On image 139 (`person.chair.tv`, threshold 0.30) the float detector finds 8 of the int8 detector's 10 boxes, and all 8 match (IoU >= 0.5, same label). The two missing ones were low-score chairs sitting right at the threshold. On the 24-image prompt with five classes the float model returned *more* objects (90 vs 78). So the float model is not simply "fewer boxes"; it scores borderline objects differently. Parity with the app stays available (int8 on CPU reproduces its boxes); the float detector is the fast option, and its precision/recall against ground truth is to be measured in part 2 (train YOLO on its labels, report mAP).

## Memory
Peak RSS 2.1 GB (serial) to 2.8 GB (pipelined) for the whole pipeline with the Large segmenter, including the float detector.
