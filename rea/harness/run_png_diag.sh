#!/bin/sh
# Diagnostic: lossless full-size PNG (A) and pre-resized 1200x800 PNG (B) of the same image, through the real app.
D=~/r3a/harness/drive.sh
$D 30-open mousemove 30 65 click 1
WAIT=2 $D 31-path type --delay 20 /home/probe/data2
WAIT=3 $D 32-enter key Return
WAIT=4 $D 33-enter2 key Return
for k in a b; do
  WAIT=3 $D 34-$k-focus mousemove 440 99 click --repeat 3 1
  $D 35-$k-sel key ctrl+a
  $D 36-$k-type type --delay 30 "person.chair.tv"
  WAIT=25 $D 37-$k-sent mousemove 667 99 click 1
  $D 38-$k-next mousemove 30 93 click 1
done
echo finished > ~/r3a/runs/png_diag.done
