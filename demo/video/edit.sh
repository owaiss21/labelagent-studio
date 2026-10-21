#!/bin/bash
# Speed up the waits and add captions, using the markers record.sh wrote.
# usage: edit.sh raw.mp4 final.mp4     (expects raw.mp4.marks next to the video)
set -e
IN=$1; OUT=$2; M="$IN.marks"
FONT=$(fc-match -f '%{file}' 'DejaVu Sans:bold' 2>/dev/null || echo /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf)
t() { awk -v k="$1" '$1==k {print $2}' "$M"; }
INTRO=$(t intro); AS=$(t auto_start); AE=$(t auto_end); ME=$(t manual_end); RE=$(t review_end); GS=$(t agent_start); GE=$(t agent_end); END=$(t end)

# name start end speed caption
SEGS=(
"a $INTRO $AS 1 Label Studio - a lightweight labeller rebuilt in Rust"
"b $AS $AE 6 Auto-label 200 images from one phrase (GPU, sped up)"
"d $AE $ME 1 Click an object to segment it with SAM 2, then add keypoints and save"
"c $ME $RE 1 Review the results"
"e $RE $GS 1 Now the agent - describe the whole job in one sentence"
"f $GS $GE 14 The agent plans, labels, self-reviews, exports and trains (sped up)"
"g $GE $END 1 Reviewed labels, ready for training"
)
FILTER=""; CONCAT=""; i=0
for s in "${SEGS[@]}"; do
  set -- $s; n=$1; st=$2; en=$3; sp=$4; shift 4; cap="$*"
  FILTER+="[0:v]trim=start=$st:end=$en,setpts=(PTS-STARTPTS)/$sp,drawbox=x=0:y=ih-162:w=iw:h=46:color=black@0.62:t=fill,drawtext=fontfile=$FONT:text='$cap':fontcolor=white:fontsize=26:x=(w-text_w)/2:y=h-150[v$i];"
  CONCAT+="[v$i]"; i=$((i+1))
done
FILTER+="${CONCAT}concat=n=$i:v=1:a=0[out]"
ffmpeg -y -loglevel error -i "$IN" -filter_complex "$FILTER" -map "[out]" -c:v libx264 -preset medium -crf 20 -pix_fmt yuv420p "$OUT"
echo wrote "$OUT"
