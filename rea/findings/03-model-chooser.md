# 03 - Model chooser

Evidence: `rea/evidence/06-model-menu.png`, `08-search-ground.png`. Method: click + screenshot.

## Observed (confidence: high)
- Clicking `No Model` opens a **flyout panel** over the left side of the canvas: a `Search models` box on top, then a scrollable list **grouped by provider** (bold provider name + small logo, entries beneath, thin dividers between groups).
- Groups seen at the top of the list: **Custom** (`...Load Custom Model`), **CVHub** (`Remote-Server`), **Alibaba** (`DAMO-YOLO-L/M/S/T`), **BRIA-AI** (`RMBG v1.4`, `RMBG v2.0`, `RMBG v2.0 Quantized`), **CreateAI** (`CLRNet`, ...). The list continues below (scrollbar).
- Typing in the search box filters live and keeps only matching groups: `grounding` leaves one group, **IDEA-Research**, with four entries: `GroundingDINO (API)`, `GroundingDINO (SwinB-QInt8)`, `GroundingDINO (SwinT-QInt8)`, `GroundingSAM2`.
- Implication for the rebuild: models are a flat registry with `provider`, `display name`; selection UI is search + grouped list; a custom-model loader and a remote-server option exist.

## Open
- Select `GroundingDINO (SwinT-QInt8)` and observe: download progress UI, file/network activity, post-load controls.
