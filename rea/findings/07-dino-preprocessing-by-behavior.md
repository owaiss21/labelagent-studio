# 07 - Text-to-box preprocessing, recovered from behavior

Method: no look inside the app. Inputs: the ONNX file the app downloaded (copied from the container), the probe image, and the JSON the app saved (oracle, finding 06). I ran the model myself under candidate preprocessing and compared to the oracle. Scripts: `rea/reconstruction/dino_probe{,2,3}.py`.

Method: sizes, normalization, resizers, channel order and rounding were swept as candidates, and the app's output decided.

## Graph facts observed from the model file / runtime (confidence: high)
- Inputs `img` [B,3,H,W], `input_ids`, `attention_mask`, `position_ids`, `token_type_ids` (int64/bool) and `text_token_mask` [B,L,L]; outputs `logits` [B,Q,L], `boxes` [B,Q,4]. So **tokenization and text masks are the caller's job**.
- The exported graph **only runs at certain image sizes**: 1200x800 and 640x426 ran, 800x1200 returned garbage/0 boxes, and 800x800, 1024x1024, 1200x1200 crashed with a baked-in Reshape error. So the real app is effectively forced to 1200x800-class input.

## Winning recipe (matches the app best) - confidence: medium-high
1. Image as **RGB**.
2. **Resize directly to 1200x800 (squash, no aspect preservation)** with **OpenCV bilinear (`INTER_LINEAR`)**. PIL bilinear/bicubic and OpenCV area/cubic all score worse; letterbox/pad variants (top-left or centered) score worse.
3. `/255`, subtract ImageNet mean (0.485, 0.456, 0.406), divide by std (0.229, 0.224, 0.225). Skipping normalization scores worse. BGR order scores worse.
4. Text: lowercase, ensure trailing `.`; BERT-uncased WordPiece; per-phrase block-diagonal `text_token_mask` and restarting `position_ids` at each `.`/special token (standard Grounding DINO handling; `bert-base-uncased` tokenizer file from the public hub gives the same token ids the model accepts).
5. `sigmoid(logits)`, keep query if **max over tokens > 0.30**.
6. Box = normalized `cx,cy,w,h` x (image W,H); convert to corners; **truncate toward zero to integers** (round() scores worse), clamp to [0, W-1] / [0, H-1].

## Score against the oracle (prompt `person.chair.tv`, image 139, 10 oracle boxes)
| Variant | Boxes found | Exact-coordinate matches | Mean worst-coordinate error |
|---|---|---|---|
| squash 1200x800, cv2 linear, ImageNet norm, truncate | 9 | **5/10** | 2.2 px |
| pad-top-left / centered variants | 9-10 | 2/10 | 1.6-2.6 px |
| PIL bilinear resize | 9 | 4/10 | 3.5 px |
| no normalization | 8 | worse | >3 px |
Mean absolute score error of best variant: 0.008.

## What is not matched yet (honest gap)
- Not bit-exact: half the boxes differ by 1-4 px and one oracle box (score 0.302, just above the 0.30 threshold) is missing in my run. The weights are int8-quantized, so tiny differences in input pixels (decoder, interpolation rounding, float precision) move scores by ~0.01 and flip borderline boxes. Remaining likely causes: how the app produced its pixel array (Qt decode / conversion), float precision, exact coordinate rounding path.
- Only one image and one prompt checked so far.

## Rebuild implications
- A small Rust port needs: JPEG/PNG decode, bilinear resize (OpenCV-style half-pixel), the normalization above, a BERT WordPiece tokenizer + text-mask builder, ONNX Runtime (or another runtime) for the int8 model, sigmoid/threshold, integer truncation. Target tolerance: <= 4 px, same boxes except borderline scores.

## Next
- Confirm on the other 3 images and other prompts/thresholds (replication).
- Try to close the gap: copy the app's exact decode/resize path candidates; compare scores per box.
