# Demo results

One sentence ("Label every worker's hard hat, and flag anyone who is not wearing one.") and 200 raw images of the public hard-hat set. One command labels the images, exports a YOLO dataset and trains YOLO11n (60 epochs, 416 px). RTX 4090.

Trained detector, evaluated on 500 held-out images (hard_hat vs helmet, no_hard_hat vs head):

| | helmet AP | head AP | mAP |
|---|---|---|---|
| IoU 0.5 | 0.548 | 0.587 | 0.567 |
| IoU 0.3 | 0.616 | 0.615 | 0.615 |

For reference, the same detector trained on the dataset's own human labels for the same 200 images scores helmet 0.858 and head 0.811 at IoU 0.5.

Boxes kept: hard_hat 499, no_hard_hat 352.

| step | seconds |
|---|---|
| plan | 8.0 |
| detect | 28.9 |
| VLM review | 156.7 |
| train YOLO11n | 82.6 |
| total, one command | about 276 |
