#!/bin/sh
# Drive the real app: next image, set prompt, Send. Run on the server. Oracle JSONs are written by the app beside each image.
D=~/r3a/harness/drive.sh
step() { # name prompt
  $D "$1-next" mousemove 30 93 click 1
  WAIT=3 $D "$1-focus" mousemove 440 99 click --repeat 3 1
  $D "$1-typed" key ctrl+a
  $D "$1-typed2" type --delay 30 "$2"
  WAIT=25 $D "$1-sent" mousemove 667 99 click 1
}
step 20-img285 "person.bear.tree"
step 21-img632 "bed.pillow.lamp.window"
step 22-img39769 "cat.remote.couch"
echo finished > ~/r3a/runs/probe_set.done
