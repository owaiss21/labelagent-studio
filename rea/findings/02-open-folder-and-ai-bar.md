# 02 - Opening a folder; auto-label bar

Method: scripted clicks/typing in the virtual display, screenshots only. Evidence: `rea/evidence/01-open-click.png`, `03-dir-opened.png`, `05-ai-click.png`.

## Open Directory (first toolbar button) - confidence: high
- Opens a **non-native Qt-style file dialog** titled `X-AnyLabeling - Open Directory`: "Look in" combo with back/forward/up/new-folder/list/detail buttons, places sidebar (Computer, home), file table (Name, Size, Type, Date Modified), a `Directory:` text field, `Choose` and `Cancel` buttons, `Files of type: Directories`.
- Typing a path into `Directory:` and pressing Enter navigates; a second Enter (Choose) opens the folder. Starts in the user's home directory.

## After a folder is opened - confidence: high
- Window title becomes `X-AnyLabeling - <file name> [Unchecked] [<W>x<H>] [<index>/<total>]`, e.g. `X-AnyLabeling - 000000000139.jpg [Unchecked] [640x426] [1/4]`.
- The first image (sorted by name) loads and is shown scaled to fit the canvas width with a vertical scrollbar; a thin dotted green border outlines the image area.
- **File list** (bottom right) lists full paths, one per row, each with a checkbox and a status circle; images are listed in name order. The search box filters it.
- Right-top panel title changes from `Description` to `Image Description`.

## Auto-label bar (sparkle toolbar button, near the bottom of the left toolbar) - confidence: high
- Status bar text changes to `Auto Labeling`.
- A bar appears above the canvas: a model button labelled **`No Model`** (click opens a model chooser - not yet inspected), a thin separator, and a status line `Ready!` beneath it. The canvas moves down to make room.
- A floating **Canvas Display** panel appears bottom-left over the canvas (collapsible via a chevron): sliders **Opacity** (default 100%), **Brightness** (default 1.00), **Contrast** (default 1.00), each with a reset button.

## Open
- Model chooser contents; what appears after a model is chosen (prompt box, thresholds, run buttons); whether weights are downloaded on selection (watch network/filesystem).
