# Scenario for record.sh (window 1280x800; coordinates measured from a screenshot)
wait_s 3
# 1. Auto-label the whole folder from a sentence
click 270 73
type_text "hard hat. head"
wait_s 1
click 913 73
wait_s 70
key d; wait_s 1.5; key d; wait_s 1.5; key d; wait_s 1.5
# 2. Manual tools: draw a box, select it, delete it, undo
click 553 52
wait_s 1
drag 600 420 700 520
wait_s 1.5
click 509 52
wait_s 0.5
key Delete
wait_s 1.2
key ctrl+z
wait_s 1.5
key ctrl+s
wait_s 2
# 3. The agent: one sentence, everything else automatic
click 430 31
type_text "Label every worker's hard hat, and flag anyone who is not wearing one."
wait_s 1
click 754 31
wait_s 190
key d; wait_s 1.5; key d; wait_s 1.5; key d; wait_s 2
