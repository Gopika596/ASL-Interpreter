# Implemented upgrade status — 18 November 2026

## Scope and preservation

User clarified personal, academic, scholarship and portfolio evaluation only. Research-use training is authorized. Existing `results/upgrade_backup_2026-11-18` was retained without overwriting it. The FINAL100 baseline hash remains `0570e8fff2f2ddb92430d621d303da3e1c0b634d13a5204cc26946025cefde4a`. Prior left-hand, 1/2 priority, empty-input, hand-loss, stale-response and smoothing-reset fixes remain.

The three engineering paths are implemented and wired into the existing app. Professional live accuracy is NOT established. In particular the Top-10 word candidate does not meet a high-reliability claim.

## Static classifier

ASL-HG source: https://data.mendeley.com/datasets/j4y5w2c8w9/1 ; DOI 10.17632/j4y5w2c8w9.1, CC BY 4.0. Authors: Md. Famidul Islam Pranto, Md. Rifatul Islam, Md. Ali Akbor, Nabonita Ghosh, Md. Rahatun Alam, Sudipto Chaki, Md Masudul Islam. Training parquet mirror: https://huggingface.co/datasets/juanjodurillo/asl-hg . Source checksum is recorded in `scripts/fetch_upgrade_assets.py`. No source test parquet was loaded.

Two 96-tree random forests use 81 features: 63 wrist-centered/palm-scaled world coordinates, eight 3D joint-flexion cosines, ten pairwise fingertip distances. Left-hand X is reflected. Separate LETTERS/NUMBERS classifiers resolve category-dependent shapes. J/Z remain trajectory rules. Browser consumes exported JSON and raw world landmarks, avoiding a training/live EMA mismatch. Python/browser feature and prediction parity were tested.

Fixed training failure caused by numeric-looking digit strings in balanced class weights using explicit integer encoding. Retrained and exported both forests to `frontend/models/static_classifier.json`. Source extraction yielded 22,472 usable examples; detector failures are recorded in `ml_pipeline/models/static_upgrade/extraction.json` and excluded from the following classifier metrics.

| Category | Train | Validation | Raw accuracy | Threshold | Accepted precision | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| LETTERS | 11973 | 2994 | 99.80% | 0.6 | 100.00% | 99.40% |
| NUMBERS | 6004 | 1501 | 100.00% | 0.5 | 100.00% | 99.93% |

These are image-disjoint, exact-deduplicated validation results, not signer-independent or live-camera accuracy. Near-duplicate images and signer overlap may inflate results. ASL-HG uses a two-hand zero variant; choosing the largest hand loses part of that evidence. Full world geometry does not guarantee visibility of occluded fingers. Original image extraction uses IMAGE mode; browser tracking uses VIDEO mode, so detector-domain mismatch remains even though classifier feature math matches. Numbers selected .50 on validation rather than forcing .65. All thresholds are adjustable in the app.

## Holistic words

Loaded and verified the existing WLASL-derived broad candidate and trained a separate Top-10+OTHER head. Source: https://github.com/dxli94/WLASL ; research/academic use only. Local video archive and original mapping are consumed by `scripts/train_holistic_upgrade.py`. The broad model covers 98 labels, with 587 training and 134 validation clips. Original train/validation splits share 34 signers; do not describe this as signer-independent. Test video pixels and test predictions were not used.

Both hands, shoulder-centered wrist x/y locations and velocities, nose/shoulder reference points, and presence masks produce 30×146 features. Raw timestamped observations are resampled over a trailing two-second window; both offline training and live HTTP requests call the same `app/ml/holistic_features.py` including smoothing/scaling. Image aspect ratio is corrected. Local hand Z is wrist-relative, never falsely treated as torso depth. All 134 saved validation windows reproduce the cached features exactly. Sparse/missing pose data are masked. Browser acquisition uses both HandLandmarker and PoseLandmarker.

Broad validation: 54/134 correct (40.30%); top-5 97/134 (72.39%). At .65, 31/134 are accepted, 24 correct and 7 wrong: 77.42% accepted precision, 23.13% clip coverage. These clips/splits differ from FINAL100's old MS-ASL validation, so this is not a controlled baseline accuracy comparison.

Top-10: AGAIN, BAD, BATHROOM, BEAUTIFUL, BIG, BIRD, BLACK, BLUE, BOOK, BORED, plus OTHER negatives during training. At .60, 20/134 validation clips emit target words: 7 correct, 13 wrong (35% accepted precision, 14.93% total coverage). Target-only raw accuracy is 7/16 (43.75%); target coverage is 43.75%. The mode is labeled experimental. Filtering or temporal voting cannot be claimed to repair these errors without live evidence.

| Target | Validation support | Raw F1 |
|---|---:|---:|
| AGAIN | 2 | 0.500 |
| BAD | 2 | 0.400 |
| BATHROOM | 1 | 0.000 |
| BEAUTIFUL | 2 | 0.000 |
| BIG | 2 | 0.571 |
| BIRD | 2 | 0.333 |
| BLACK | 2 | 0.333 |
| BLUE | 1 | 0.000 |
| BOOK | 1 | 0.400 |
| BORED | 1 | 0.000 |

## Stability and interface

LETTERS / NUMBERS / WORDS mode switching separates character commits from word commits. Static recognition retains hold confirmation and a release latch. Holistic words use two matching predictions in three responses, with uncertainty reset and a repeated-label latch. Hand loss cancels stale results and clears histories. The main display and skeleton annotation now show confirmed labels instead of raw frame candidates. Hold progress and separate letter/number/word confidence sliders are visible. Top-10 and broader vocabulary are selectable.

Temporal behavior has regression coverage but was not optimized on a labeled live-camera stream. Confidence calibration above is per isolated validation clip, not final temporal displayed-word precision. Slider changes are manual overrides of calibrated defaults, not recalibration.

## Verification and limitations

42 targeted Python tests passed; 590 synthetic geometry cases passed; temporal gate, stale-response, no-hand, validation scoring and sentence output checks passed. All 100 sampled real static validation predictions match Python/browser labels and probabilities. `scripts/verify_upgrade_models.py` verifies shared features and real HTTP handler predictions via Flask's test client; details are in `results/upgrade_verification_2026-11-18.json`.

Browser smoke check loaded the app at http://127.0.0.1:5001 and showed the model-backed confidence sliders (.60 letters, .50 digits, .60 Top-10), all ten word labels and vocabulary selector. MediaPipe hand and pose modules initialized. However, video had no stream, zero dimensions and readyState 0; no camera frame arrived. Therefore webcam recognition accuracy and live FPS were not measured. No fabricated camera or test-set results are included.

## Reproduction

From the project directory:

```powershell
.\.venv\Scripts\python.exe scripts/train_static_upgrade.py
.\.venv\Scripts\python.exe scripts/train_holistic_upgrade.py
.\.venv\Scripts\python.exe scripts/calibrate_holistic_upgrade.py
.\.venv\Scripts\python.exe scripts/train_top10_upgrade.py
.\.venv\Scripts\python.exe scripts/verify_upgrade_models.py
node --experimental-default-type=module scripts/check_static_export.mjs
.\.venv\Scripts\python.exe -m app.main
```

The trainers use existing public-source caches; no manual webcam collection is required. Re-running writes the isolated upgrade artifacts, never FINAL100. Full per-class reports are in `ml_pipeline/models/static_upgrade/validation.json`, `ml_pipeline/models/holistic_upgrade/metadata.json` and `top10_metadata.json`. Preserve dataset attribution and research-use limits when sharing a portfolio; publication of code is distinct from redistribution of source videos.
