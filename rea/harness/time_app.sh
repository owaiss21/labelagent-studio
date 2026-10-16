#!/bin/sh
# Time the real app (GroundingSAM2 bar layout): set prompt, click Send, wait until the image's JSON is rewritten. Server-side.
# usage: time_app.sh <image-stem> <prompt> <tag>
D=~/r3a/harness/drive.sh; J=/home/probe/data/$1.json
m0=$(docker exec probe stat -c %Y.%y $J 2>/dev/null)
$D "$3-focus" mousemove 350 99 click --repeat 3 1
docker exec probe xdotool key ctrl+a; docker exec probe xdotool type --delay 20 "$2"
t0=$(date +%s.%N)
docker exec probe xdotool mousemove 428 99 click 1
for k in $(seq 1 600); do
  m1=$(docker exec probe stat -c %Y.%y $J 2>/dev/null)
  [ "$m1" != "$m0" ] && break
  sleep 0.25
done
t1=$(date +%s.%N)
echo "$3 image=$1 prompt=$2 seconds=$(echo "$t1 - $t0" | bc)"
docker exec probe ps -eo rss,args | grep "X-AnyLabeling" | grep -v grep | sort -rn | head -1 | awk '{printf "rss_mb=%d\n", $1/1024}'
