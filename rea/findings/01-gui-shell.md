# 01 - GUI shell at first launch

Method: boundary only. App run in a container with a virtual 1600x900 display and window manager; observed via screenshot. Evidence: `rea/evidence/00-launch.png`. Only stdout/stderr and pixels used.

## Harness fact
- The CPU Linux build launches in an unprivileged container in about 45 s (first start) and shows a main window. Its stdout reports it "Initializing config from local file" at `~/.xanylabelingrc` (a per-user config file is created/used). A locale warning appears for non-UTF-8 locales.

## Window (confidence: high, direct observation)
- Title: `X-AnyLabeling`. Status bar text: `X-AnyLabeling v4.1.3 - A lightweight, efficient, and unified cross-platform desktop application for AI-assisted annotation of text, image, video, and multimodal data.`
- **Menu bar:** File, Edit, View, Theme, Language, Upload, Export, Tool, Train, Help.
- **Mode/shortcut hint line** above the canvas: `Mode: Editing | Shortcuts: Previous(A), Next(D), Rectangle(R), Polygon(P), Rotation(O), Quadrilateral(T), Settings(Ctrl+0)`. Top-right of that line: two icon buttons (a command-key glyph and a panel-toggle glyph).
- **Left vertical toolbar** (icon-only, ~28 buttons, scrollable): open, next, previous, save, delete, polygon-like icon, heart-shaped (likely keypoint/pose), magic wand (likely AI), rectangle, 3D box-like cube, diamond, parallelogram, circle, line, point, line-strip, brush, edit, cancel, undo, redo, a selection-wand, eye, play, a sparkle/AI icon (highlighted), chat bubble, help, target, image. Exact tool names are unconfirmed until hover/click.
- **Central canvas:** large white area, empty before an image is loaded.
- **Right column**, top to bottom: `Description` panel, `Labels` panel, `Shapes` panel (each with a checkbox, ticked), then a file search box (`Search files...`) with a settings gear, then the file list.
- Light theme by default; default window opens at screen size.

## Open
- Click through every menu, toolbar button, and dialog; capture each state.
- Find the auto-label entry point (sparkle/AI toolbar button, Tool menu).
