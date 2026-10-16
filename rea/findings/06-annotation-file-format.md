# 06 - Annotation file (what the app writes)

Method: read the file the app wrote next to the image after the run in finding 05. Evidence: `rea/evidence/139-tvpersonchair.json` (copied verbatim from the container).

## Location and name (confidence: high)
- Written **beside the image**, same base name with `.json`: `000000000139.jpg` -> `000000000139.json`. File mode `0600`.
- Written automatically around inference time and on `Ctrl+S` (mtime matched the run); the UI keeps the file-list checkbox in sync.

## Schema (confidence: high, direct)
Top level keys in order: `version` ("4.1.3"), `flags` ({}), `checked` (false), `shapes` (list), `imagePath` (base name only, relative), `imageHeight` (426), `imageWidth` (640), `imageData` (present, no image embedded).
Indent: 2 spaces; every array element on its own line (Python `json.dump(indent=2)` style).

Each shape: `label` (str), `score` (float, full double precision, e.g. `0.8075845241546631`), `points` (list of `[x, y]`), `group_id` (null), `description` (null), `difficult` (false), `shape_type` ("rectangle"), `flags` (null), `attributes` ({}), `kie_linking` ([]).

## Geometry (confidence: high)
- Rectangles are stored as **four corners**, order **top-left, top-right, bottom-right, bottom-left**, i.e. `[x1,y1],[x2,y1],[x2,y2],[x1,y2]`.
- Coordinates are **in original image pixels** and are **whole numbers stored as floats** (`6.0`, `165.0`) - the model output is rounded/truncated to integers before saving.
- Right edge reached `639.0` on a 640-wide image (tv at x 557..639): boxes clamp to the image (max index width-1).

## Result of `person.chair.tv` at 0.30 on this image (reference probe data)
10 shapes: tv x2 (0.808, 0.403), person x2 (0.827, 0.554), chair x6 (0.302-0.402). Shapes are **not sorted by score or class**; first tv, then person, chair, person, chair, chair, tv, chair, chair, chair, which looks like the model's query order. Lowest score 0.302 (>= 0.30). Confirms finding 05: no NMS, overlapping same-class boxes persist.

## Rebuild implications
- Reuse this schema exactly (it is a de-facto format; compatible tools read it).
- Keep scores as doubles, integer-rounded pixel coordinates, clamp to [0, W-1] / [0, H-1].
- Reference outputs like this one become the **regression oracle** for the reconstruction: same image + prompt + threshold -> same boxes within 1 px.

## Open
- Integer rounding rule (round vs truncate): decide with tensors at the runtime boundary.
- Box ordering rule; how `Replace (Off)` merges.
