# 04 - Model download and on-disk layout

Method: `docker diff` of the container filesystem before/after, directory listings, screenshots. All observations are at the process boundary (what it writes, what the UI shows). Evidence: `rea/evidence/10-after-select.png`.

## Trigger and UI (confidence: high)
- Choosing a model from the chooser starts a **download on first use**. The auto-label bar then shows the model name (greyed while busy), a blue **progress bar** across the canvas width, byte counter text `171.3MB / 171.3MB  (100%)`, and a `Cancel` button.
- Download of GroundingDINO (SwinT-QInt8) finished in ~1-3 minutes on the server link.

## Files the app creates (confidence: high)
| Path (under home) | What |
|---|---|
| `.xanylabelingrc` | per-user settings file, created at first run |
| `xanylabeling_data/models/<model-id>-r<YYYYMMDD>/<file>.onnx` | downloaded model; in-flight file is `<file>.onnx.part`, then finalized to `.onnx` |
| `xanylabeling_data/models.json` | registry/state of all models |
| `.cache/X-AnyLabeling/updates/<id>` | update-check cache dir |
| `.cache/Microsoft/DeveloperTools/.onnxruntime/{deviceid,onnxruntime.db...}` | ONNX Runtime's own local cache - tells us the **ONNX Runtime library is in the process** |
| `.config/QtProject.conf` | Qt settings file - tells us the GUI toolkit writes a Qt config (the toolkit is Qt-family) |

- Model dir name: `groundingdino_swint_ogc_quant-r20231024` = `<id>-r<date>`; model file: `groundingdino_swint_ogc_quant.onnx`, **179,597,886 bytes**.
- `.part` rename pattern means downloads are atomic-ish (partial file kept until complete).

## `models.json` (confidence: high for structure seen)
JSON `{"models_data": {<Provider>: {<model-id>-r<date>: {"selected": bool, "favorite": bool, "display_name": str}}}}`. Providers seen: `Custom`, `CVHub`, `Alibaba`, ... Entries carry `selected` and `favorite` flags - the UI likely supports favoriting.
Examples: `Custom/load_custom_model`, `CVHub/remote_server-r20251104`, `Alibaba/damo_yolo_l-r20231001`.

## Rebuild implications
- Model registry file + per-model directory + `.part` download with progress and cancel.
- Small-binary goal: do not bundle weights; download on demand (same as target).

## Open
- Network side: which host/URL served the file (needs a network trace; container `tcpdump` as root).
- Post-load controls and the prompt box.
