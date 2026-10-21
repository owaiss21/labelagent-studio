#!/bin/bash
# Record the Label Studio GUI under a virtual display while xd drives it.
# usage: record.sh <images_dir> <out.mp4> [scenario.sh]
# Needs: Xvfb, ffmpeg, and a running container `xd` (image with xdotool + openbox, X socket mounted).
# The scenario sources `ui` helpers: click X Y, type_text "...", key NAME, wait SECONDS.
set -e
IMAGES=$1; OUT=$2; SCENARIO=${3:-$(dirname "$0")/scenario.sh}
R=${LABEL_HOME:-$HOME/r3a}
export DISPLAY=:98
pkill -f "Xvfb :98" 2>/dev/null || true
rm -f /tmp/.X98-lock
Xvfb :98 -screen 0 1280x800x24 >/dev/null 2>&1 &
sleep 2
docker exec -d -e DISPLAY=:98 xd openbox
sleep 1
export LABEL_HOME=$R
LABELGUI_FRAMELESS=1 LIBGL_ALWAYS_SOFTWARE=1 "$R/rust/target/release/labelgui" "$IMAGES" >/tmp/labelgui.log 2>&1 &
GUI=$!
sleep 4
ffmpeg -y -loglevel error -f x11grab -framerate 20 -video_size 1280x800 -i :98 -c:v libx264 -preset veryfast -crf 20 -pix_fmt yuv420p "$OUT" &
REC=$!
sleep 1
T0=$(date +%s.%N)
: > "$OUT.marks"
xd() { docker exec xd xdotool "$@"; }
click() { xd mousemove "$1" "$2"; sleep 0.25; xd click 1; sleep 0.4; }
rclick() { xd mousemove "$1" "$2"; sleep 0.2; xd click 3; sleep 0.4; }
drag() { xd mousemove "$1" "$2"; sleep 0.2; xd mousedown 1; sleep 0.2; xd mousemove_relative --sync 20 10; xd mousemove "$3" "$4"; sleep 0.3; xd mouseup 1; sleep 0.5; }
type_text() { xd type --delay 70 "$1"; sleep 0.4; }
key() { xd key "$1"; sleep 0.4; }
mark() { echo "$1 $(python3 -c "import time;print(round(time.time()-$T0,2))")" >> "$OUT.marks"; }
wait_s() { sleep "$1"; }
shot() { ffmpeg -y -loglevel error -f x11grab -video_size 1280x800 -i :98 -frames:v 1 "/tmp/$1.png"; }
source "$SCENARIO"
sleep 2
kill -INT $REC 2>/dev/null || true
wait $REC 2>/dev/null || true
kill $GUI 2>/dev/null || true
pkill -f "Xvfb :98" 2>/dev/null || true
echo recorded "$OUT"
