# Scenario for record.sh (frameless 1280x800 window; coordinates measured from screenshots of the app)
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
wait_s 1.5
# 2. Manual tools on the first image: a new class, smart select (SAM), keypoints
mark manual_start
click 1085 249
type_text "person"
click 1242 249
wait_s 1
click 33 290
wait_s 7
click 440 395
wait_s 2.5
click 440 330
wait_s 2.5
key Return
wait_s 1.5
click 590 410
wait_s 2.8
key Return
wait_s 1.5
click 33 340
wait_s 0.8
click 735 296
click 731 292
click 739 292
click 727 296
click 743 296
click 712 330
click 757 330
click 706 372
click 764 375
click 700 408
click 770 410
click 718 410
click 752 410
click 716 470
click 756 470
click 714 522
click 758 522
wait_s 1.5
click 33 90
click 735 340
wait_s 1.5
click 1237 27
wait_s 3
mark manual_end
# 3. Review a few images
key d; wait_s 2.2; key d; wait_s 2.2; key d; wait_s 2.5
mark review_end
# 4. The agent: one sentence, everything else automatic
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
