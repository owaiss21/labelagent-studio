# 09 - Why exact coordinates never matched, and the right way to score it

> Update (finding 10, Tier 2): the remaining gap was an ONNX Runtime version mismatch (app bundles 1.31.0). Under 1.31.0 all scores match to 4 decimals. The fair-metric advice stands for cross-machine tests; the "cannot be matched by guessing" conclusion below is superseded.

Context: finding 08 reported the crowded image (139) as 5/10 exact with an 18 px "max error". That looked like a wrong reverse-engineering. This note shows it was mostly the wrong yardstick, and what is still unexplained.

## Experiments (all black-box: app outputs vs my runs of the same downloaded ONNX file)
1. **Decode and resize in the app match mine.** The app produced *identical* output (same scores to 4+ decimals) for (a) the JPG, (b) a lossless full-size PNG of it, and (c) a PNG already resized to 1200x800 by my OpenCV bilinear. So the app's decode and resize are equivalent to mine (`rea/evidence/oracle-a_full.json`, `oracle-b_1200x800.json`, `139-tvpersonchair.json`).
2. **Text inputs (padding to 256, position ids, mask variants, caption spacing), ONNX Runtime graph-optimization level, thread count, ORT versions 1.18-1.23, float32 vs float64 normalization**: none produced a clean exact match (`dino_probe4..6.py`). Several made things clearly worse, so the recipe's text handling is right.
3. **Normalization constants** (float vs rounded vs truncated mean/std, 25 combinations): results scatter between 0.016 and 0.05 score error with no clean winner (`dino_probe8.py`).
4. **Noise sensitivity** (`dino_noise.py`): multiplying the entire input by 1.000001 changes my own query scores by 0.07 on average (max 0.26) and reshuffles box slots; adding +-0.25 gray-level noise changes them by ~0.12. The int8 detector is numerically chaotic: its top-k query selection and dynamic quantization amplify last-bit differences.

## Conclusion (confidence: high)
- Bit-exact agreement cannot be established by guessing preprocessing: any sub-level difference (a different ONNX Runtime build, CPU kernel choice, summation order) moves scores by a few hundredths and swaps borderline boxes. The earlier sweeps were fitting noise.
- The right comparison is **detection-style**: match boxes by class and overlap, ignore score jitter, and treat boxes within the noise floor of the threshold as optional.

## Score with the fair metric (`dino_eval.py`, 4 images, 21 app boxes)
| Image | App | Mine | Matched (same class, IoU >= 0.5) | Mean IoU | Unmatched |
|---|---|---|---|---|---|
| 139 crowded | 10 | 9 | 9 | 0.991 | app: chair 0.335 |
| 285 bear | 1 | 1 | 1 | 1.000 | - |
| 632 bedroom | 5 | 6 | 5 | 0.996 | mine: pillow 0.305 |
| 39769 cats | 5 | 5 | 5 | 1.000 | - |
| **Total** | 21 | 21* | **20 / 21** | **0.995** (min 0.969) | |

\* 21 detections in mine as well; one app box missing, one extra of mine.

So on every matched box the overlap is >= 0.969; the "18 px" in finding 08 came from nearest-coordinate matching to the one box my run did not produce. The two unmatched boxes sit at scores 0.335 and 0.305 against a 0.30 threshold, inside the measured noise floor.

## What I still cannot claim
- I have **not** identified the app's exact numeric path (its ORT build/CPU kernel), only shown it is not needed for functional equivalence.
- Only four images and four prompts; the missing 0.335 box is a real, if small, discrepancy.
- A different machine will also produce slightly different borderline boxes from the same app. Tests must therefore use tolerance.

## Rebuild implication
Acceptance test for the port: class-aware greedy matching at IoU >= 0.5, recall and precision >= 0.95, mean IoU >= 0.98 on the probe set, with borderline (|score - thr| < 0.05) boxes excluded from both counts.
