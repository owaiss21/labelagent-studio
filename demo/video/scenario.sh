# Scenario for record.sh (frameless 1280x800 window; coordinates measured from screenshots of the redesigned UI)
mark intro
wait_s 4
# 1. Auto-label the whole folder from a phrase
click 1094 84
click 1113 165
type_text "hard hat. head"
wait_s 1
mark auto_start
click 1113 443
wait_s 56
mark auto_end
click 1003 84
wait_s 1
key d; wait_s 2; key d; wait_s 2; key d; wait_s 3
# 2. Manual tools: add a class, draw two boxes, delete one from the list, undo, save
mark manual_start
click 1085 249
type_text "glove"
click 1242 249
wait_s 1
click 33 140
drag 360 364 396 394
wait_s 1.5
drag 244 492 281 524
wait_s 2
click 33 90
click 1248 444
wait_s 2
key ctrl+z
wait_s 2
click 1237 27
wait_s 3
mark manual_end
# 3. The agent: one sentence, everything else automatic
click 1175 84
click 1113 188
type_text "Label every worker's hard hat, and flag anyone who is not wearing one."
wait_s 1.5
mark agent_start
click 1113 314
wait_s 420
mark agent_end
key d; wait_s 3; key d; wait_s 3
mark end
