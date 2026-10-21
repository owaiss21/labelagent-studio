# Scenario for record.sh (undecorated 1280x800 window; coordinates measured from screenshots)
mark intro
wait_s 4
# 1. Auto-label the whole folder from a sentence
click 270 53
type_text "hard hat. head"
wait_s 1
mark auto_start
click 913 53
wait_s 52
mark auto_end
key d; wait_s 2; key d; wait_s 2; key d; wait_s 3
# 2. Manual tools: add a head box, select it, delete it, undo
mark manual_start
click 553 32
click 44 534
drag 596 352 668 398
wait_s 2.5
click 509 32
click 630 380
wait_s 1.5
key Delete
wait_s 1.5
key ctrl+z
wait_s 2
key ctrl+s
wait_s 3
mark manual_end
# 3. The agent: one sentence, everything else automatic
click 430 10
type_text "Label every worker's hard hat, and flag anyone who is not wearing one."
wait_s 1.5
mark agent_start
click 753 10
wait_s 200
mark agent_end
key d; wait_s 2.5; key d; wait_s 2.5; key d; wait_s 3
mark end
