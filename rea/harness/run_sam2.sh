#!/bin/sh
# Select GroundingSAM2 in the real app, wait for the download, then run the four probe images. Server-side.
D=~/r3a/harness/drive.sh
MD=/home/probe/xanylabeling_data/models
$D 40-open mousemove 30 65 click 1
WAIT=2 $D 41-path type --delay 20 /home/probe/data
WAIT=3 $D 42-enter key Return
WAIT=4 $D 43-enter2 key Return
$D 44-modelbtn mousemove 160 99 click 1
WAIT=2 $D 45-search mousemove 240 110 click 1
WAIT=2 $D 46-typed type --delay 30 groundingsam2
WAIT=2 $D 47-pick mousemove 134 182 click 1
# wait for decoder + encoder to finish (no .part files left, both onnx present)
for k in $(seq 1 120); do
  n=$(docker exec probe sh -c "ls $MD/*sam2*/ 2>/dev/null | grep -c '\.onnx$'; ls $MD/*sam2*/ 2>/dev/null | grep -c '\.part$'")
  echo "$n" | tr '\n' ' ' >> ~/r3a/runs/sam2_wait.log; echo >> ~/r3a/runs/sam2_wait.log
  [ "$(echo "$n" | sed -n 1p)" -ge 2 ] && [ "$(echo "$n" | sed -n 2p)" = "0" ] && break
  sleep 10
done
sleep 40
WAIT=3 $D 48-ready
mkdir -p ~/r3a/work/oracle-sam2
run() { # idx prompt base
  WAIT=3 $D "5$1-focus" mousemove 440 99 click --repeat 3 1
  $D "5$1-sel" key ctrl+a
  $D "5$1-type" type --delay 30 "$2"
  WAIT=60 $D "5$1-sent" mousemove 667 99 click 1
  docker cp probe:/home/probe/data/$3.json ~/r3a/work/oracle-sam2/$3.json
  $D "5$1-next" mousemove 30 93 click 1
}
run 0 "person.chair.tv" 000000000139
run 1 "person.bear.tree" 000000000285
run 2 "bed.pillow.lamp.window" 000000000632
run 3 "cat.remote.couch" 000000039769
echo finished > ~/r3a/runs/sam2.done
