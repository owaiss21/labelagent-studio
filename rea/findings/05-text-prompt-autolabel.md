# 05 - Text-prompt auto-labeling in the GUI

Method: typed into the real app, screenshots. Evidence: `rea/evidence/11-model-loaded.png`, `14-state.png`. Image: COCO val 139 (640x426, indoor, two people, TV(s), chairs).

## Controls after the model loads (confidence: high)
- Status line: `Model loaded. Ready for labeling.`
- Auto-label bar: model button (shows chosen model name), **text prompt field** (placeholder `Enter text prompt here, e.g., person.car.bicycle`), blue **Send** button, **`Box threshold`** spin box (default `0.30`, up/down arrows), toggle button **`Replace (On)`**.
- Prompt format shown by the placeholder: **classes joined by dots, no spaces** (`person.car.bicycle`).

## Run (prompt `person.chair.tv`, threshold 0.30, Replace on) - confidence: high
- Status line after run: `Finished inferencing AI model. Check the result.`
- Result drawn as rectangles with **`<label> <score>` text** (score to 2 decimals) above each box, a translucent fill, and a **distinct colour per class** (tv: lavender, person: pink, chair: green).
- Right panels fill: **Labels** panel lists the classes found (tv, person, chair) with row colours matching the boxes; **Shapes** panel lists each box (label text, a checkbox ticked per shape, in colour).
- The current image's checkbox in the file list becomes ticked after a run (marks the image as having annotations).
- Scores seen: tv 0.81 and 0.40, person 0.83 and 0.55, chairs 0.30-0.40. The lowest score equals the threshold (0.30), consistent with "keep if score >= threshold" (or >, indistinguishable here).
- **Several heavily overlapping boxes of the same class (chairs) remain**, and a tv box plus a second tv box. So **no non-maximum suppression across or within classes** is visible in the output.
- The second tv (0.40, right) is the fireplace glass - model false positive, kept; there is no secondary filtering.

## Rebuild implications
- Prompt parsing: split on `.`; each class becomes a label.
- Post-process: keep boxes whose score passes the threshold; **do not NMS** (to match the target) - keep an optional toggle later.
- Visual spec: per-class colour palette cycling, score text formatting `0.81`.

## Open
- Exact multiplicity: how many boxes in total (read Shapes list fully / saved JSON).
- Does a second Send with Replace (Off) append? Effect of threshold changes.
- Save the annotation (Ctrl+S) and read the file the app writes: format, coordinates, rounding.
