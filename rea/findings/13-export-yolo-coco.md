# 13 - Export to YOLO and COCO (what the app writes)

Tier: **Tier 1** (GUI driven, files read). Evidence: `rea/evidence/62-export-menu.png`, `63-yolo-hbb.png`, `65-enter.png`, `71-coco.png`, `73-enter.png`, `rea/evidence/coco_export/coco_detection.json`. Input was the four annotated images from findings 05/11 (image 139 holds 10 rectangles + 10 polygons, the rest rectangles).

## Export menu (confidence: high)
Entries: YOLO HBB, YOLO OBB, YOLO Seg, YOLO Pose | VOC Detection, VOC Segmentation | COCO Detection, COCO Segmentation, COCO Keypoints | DOTA, MASK, ODVG | MOT, MOTS | PPOCR Rec, PPOCR KIE | VLM-R1 OVD.

## Flow
1. A file dialog titled `Select a specific classes file` (filter `Classes Files (*.txt)`) asks for a classes list. The file is user-supplied: one class name per line.
2. `Export options` dialog: **YOLO** has `Export path` (default `<home>/labels`), checkbox `Save with images?`, checkbox `Skip empty labels?`, Cancel/OK. **COCO** has only `Export path` (default `<home>/annotations`), Cancel/OK.
3. OK writes immediately (no confirmation).

## YOLO HBB output (confidence: high)
- One `<image-basename>.txt` per image in the export folder. **No `classes.txt` is copied** into the output.
- Line: `class_id x_center y_center width height`, 6 decimals, space separated, one line per **rectangle**. Polygons on the same image are **not** exported in HBB mode (image 139: 20 shapes -> 10 lines).
- **`class_id` = zero-based index of the label in the supplied classes file** (my file listed chair, person, tv, bear, bed, ...; tv -> 2, person -> 1, chair -> 0, bear -> 3).
- Values normalized by image width/height: `xc = (x1+x2)/2/W`, `yc = (y1+y2)/2/H`, `w = (x2-x1)/W`, `h = (y2-y1)/H`. Check: tv box (6,165,154,272) on 640x426 -> `0.125000 0.512911 0.231250 0.251174`.
- **Coordinates are clamped to the image at export**: a saved box edge of `-1` is exported as `0` (bed box: width `0.618750` = 396/640), though the saved annotation keeps `-1`.
- Lines follow the annotation file's shape order.

## COCO detection output (`coco_detection.json`, confidence: high)
- Top-level keys in order: `info`, `licenses`, `categories`, `images`, `annotations`. 4-space indent.
- `info`: year, version (app version), description, contributor, url (project), date_created (YYYY-MM-DD). `licenses`: one entry id 1 (GPL-3.0).
- `categories`: **all classes from the classes file**, ids starting at **1** in file order (used or not), `supercategory` empty string.
- `images`: sorted by file name; ids **start at 0**; fields `license` 0, `url` null, `file_name` (base name), `height`, `width`, `date_captured` null, `id`.
- `annotations`: ids start at 0 and run across all images in order; only **rectangles** (polygons ignored in Detection mode; 21 annotations from 21 rectangles); fields `id`, `image_id`, `category_id`, `bbox` `[x, y, w, h]` (floats; x,y clamped to >= 0 - the bed/lamp boxes show `0`), `area` = `w*h`, `iscrowd` 0, `ignore` 0, `segmentation` `[]`.
- Note: an annotation whose left edge was `-1` exports as `[0, 267.0, 396.0, 214.0]` (integer 0, width 396 = original right edge), i.e. clamping happens before computing width.

## Rebuild
Implemented in Rust (`labelcore::export`): YOLO HBB/Seg and COCO detection/segmentation writers with the rules above. Our own `info` block names our tool, not the reference project.

## Not yet observed
YOLO Seg/OBB/Pose, COCO Segmentation/Keypoints, VOC, DOTA, MASK output; "Save with images" / "Skip empty labels" effects.

## Verified (Rust vs the app, same annotations)
`labelcli export-app` re-exported the four app-format annotation files with `labelcore::export`; `rea/reconstruction/check_export.py` compared against the files the real app wrote:
- **YOLO HBB: 4 / 4 files byte-identical** (including the negative-edge clamp and 6-decimal formatting).
- **COCO detection: `categories`, `images`, `annotations` identical**; `info`/`licenses` intentionally differ (ours names our own tool, no copied project strings).
