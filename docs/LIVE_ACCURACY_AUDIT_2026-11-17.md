# Live recognition audit and capture workflow — 17 November 2026

## What the measurements actually establish

`results/target10_validation_2026-11-17.json` measures 28 cached validation sequences, not webcam attempts: 7 correct raw predictions (25%), 13 top-five hits (46.43%). At confidence 0.70, four sequences pass: three correct, one incorrect. The other 24 fail the confidence gate. Temporal voting and hold-time did not participate in this evaluation. Four correct raw outputs and twenty incorrect raw outputs were rejected.

AGAIN, BIRD, BOOK, BORED have zero validation support. This means unmeasured, not necessarily absent from training. BAD and BATHROOM each have 3/6 correct; BEAUTIFUL 0/7; BIG 1/7; BLACK 0/1; BLUE 0/1. There is no recorded-camera evidence here establishing which letters/digits fail or explaining a 75% live error rate. Exact causes of individual word confusions require labeled recordings; the following code defects and representation limits are confirmed, but their accuracy contribution has not been measured.

## Training versus browser inference

| Stage | Dataset/training path | Browser/live path | Finding |
|---|---|---|---|
| Pixels | OpenCV BGR converted to RGB, full frame | Full video element passed to MediaPipe | No explicit crop in either path; browser CSS mirror is display-only, not an input mirror |
| Detector | Current `HandTracker`: VIDEO, detection .6, presence .5, tracking .5; default one hand | VIDEO, detection .6, presence .5 (now explicit), tracking .5, two hands | No confirmed static/video mismatch. Python uses artificial 33 ms timestamps; browser uses elapsed time. Current scripts do not prove historical extraction settings for every cached sample |
| Sampling | Detected frames from entire clip, uniformly sampled to 30; undetected frames discarded | 30 consecutive processed video frames, variable rate; no duration resampling | Same count does not mean same sign duration: 1 second at 30 fps versus 2 seconds at 15 fps |
| Smoothing | Extraction saves unsmoothed image landmarks | EMA .45 on image and world landmarks before rules/word buffer | Confirmed feature distribution difference; raw landmarks now captured alongside smoothed values for later comparison; production smoothing left unchanged pending validation |
| Hand selection | First detected hand in single-hand extractor | Uses left stream if any left coordinate is nonzero; otherwise right | Two detected hands are not jointly modeled; a briefly visible left hand can select a mostly empty stream |
| Coordinates | Per-frame wrist subtraction / wrist-to-middle-MCP distance, 63 features | Same Python normalization applied to browser image coordinates | Matching scaling, but removes absolute wrist trajectory and body location; no torso/pose features. These are representation limitations, not a hidden scaling bug |
| Handedness | No handedness reflection in shared normalization; historical selected arm no augmentation | Word path likewise no reflection; rule engine separately uses handedness | Left/right domain differences need measured recordings; do not add an unvalidated mirror transform |
| Model | 30×63 single-hand LSTM, 100 alphabetical output labels | Same word model | Cannot recover missing second-hand/body information through threshold tuning |
| Letters/digits | Not outputs of FINAL100 | `asl_engine.js` geometry rules using world landmarks for shape and image landmarks for motion J/Z | Word-model training cannot correct the letter/digit rules |

Camera requests 1280×720 then 640×480 then a generic stream, with no fixed FPS constraint. Extraction resolution/FPS is source-dependent. Capture exports now retain video timestamps, dimensions, raw and smoothed image points, world points, and handedness.

## Confirmed defects fixed

1. `translator.js` skipped the rule engine entirely on hand loss, so its latch/motion history survived disappearance. A returning repeated letter could remain suppressed, and old trajectories could contaminate a new attempt. Hand loss now reconstructs the engine, clears smoothing/trails/votes/buffers, and invalidates pending word responses.
2. EMA history persisted for a missing hand. `hand_tracking.js` now deletes each absent hand's history, including world coordinates. Validation resets also clear it.
3. The browser zero-input check compared coordinate arrays with scalar zero, so all-zero nested sequences passed. A tested shape/finite/nonzero guard now handles both streams correctly. Backend already rejected both-zero input; this fixes the browser defense, not the historical raw accuracy.
4. A misleading voting comment claimed live superiority based on cached prefix proxies. It now explicitly states that this is not a real-camera comparison.

No model weights, label mappings, confidence thresholds, sentence formatting, speech mapping, frontend layout, or test samples were changed. Existing uncommitted work was retained.

## Acceptance and stability

Word threshold remains 0.70. Current word vote is 1-of-1, not the older 4-of-5. Client and server each gate requests at approximately two-second intervals; they are separate gates, not necessarily additive. After a commit, two accepted label responses are skipped and the same label remains latched until a different accepted label or hand-loss reset. Null responses do not consume that cooldown. This can create substantial delay between different words while hands stay visible. A 4-of-5 vote at this cadence would require at least several seconds of consistent responses. Cached isolated samples cannot validate that temporal behavior.

Letter/digit rules require confidence at least .66, no detected movement/pair-zone suppression, twelve warm-up frames, and nine votes in a twelve-frame window. A clean initial hold needs about 21 processed frames: approximately .7 seconds at 30 fps, 1.4 seconds at 15 fps. After commits there is a sixteen-frame cooldown and a fresh-hold requirement. These are rule scores, not calibrated probabilities.

Read-only confidence sweep using the previously saved validation scores:

| Cutoff | Accepted / 28 | Correct | Wrong | Coverage | Precision |
|---|---:|---:|---:|---:|---:|
| .40 | 10 | 6 | 4 | 35.71% | 60.00% |
| .50 | 9 | 6 | 3 | 32.14% | 66.67% |
| .60 | 9 | 6 | 3 | 32.14% | 66.67% |
| .70 current | 4 | 3 | 1 | 14.29% | 75.00% |
| .80 | 1 | 1 | 0 | 3.57% | 100% on one sample |

Do not select .80 as “perfect.” It hides almost every attempt. For future recorded validation compare .60/.65/.70 with 1/1, 2/3 and 4/5 votes and zero versus two-response cooldown, reporting per-attempt correctness, extra outputs, false outputs, coverage, and latency. For rules compare the existing 12/9 warmup12 against 8/6 warmup6 only on validation replay; no responsiveness alternative is claimed validated now. Include idle/no-hand and out-of-target negatives. Keep a signer-disjoint holdout untouched until selection is frozen. The previous test evaluation has not been repeated.

## Record through the existing application

No new app or screen. Start the existing server as usual, open its Live Validation panel, then opt in once through the browser developer console:

```javascript
signlangCapture.configure({
  consent: true, rights_confirmed: true,
  signer: 'signer01', session: 'camera-day01', split: 'train'
});
```

Set `rights_confirmed:true` only for recordings you own or have documented permission to use for the intended training/commercial purpose. Keep permission records separately; this flag is an attestation, not independent verification. Only landmarks are saved, no images/audio and no upload. Maximum 3,600 frames per attempt; truncated attempts are refused by preparation.

Use the existing category/expected target and Start/Finish controls. Make one complete sign per attempt, finish even if nothing is recognized, lower hands between attempts. Export results as usual: opt-in attempts now include frames, exact successfully emitted 30-frame word payloads, confidence-gated responses and observed commits. An attempt may contain multiple correlated windows. Word capture requires the word-model connection to be working; zero emitted windows is not training evidence. Score-only old exports cannot reconstruct landmarks.

Use a different signer for `split:'validation'` and another for `split:'test'`; changing the session name does not make a signer independent. Keep all recordings from a person in one split. Start with AGAIN/BIRD/BOOK/BORED, then BEAUTIFUL/BLACK/BLUE/BIG, and every failed or untested letter/digit in the exported `summary.per_class`. Also record the stronger classes to avoid a new imbalance. Capture both left/right signing and two-hand words, multiple speeds, sessions and camera distances. Do not label idle frames as words.

Disable future recording with `signlangCapture.disable()` after finishing the attempt. Exports remain local to your browser until downloaded. Refreshing discards unexported attempts.

## Validate, replay and optionally train later

From the project directory, with distinct existing export filenames:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_live_captures.py captures/train-signer01.json captures/validation-signer02.json --out results/live_capture_dataset_01
node --experimental-default-type=module scripts/replay_live_gestures.mjs captures/validation-signer02.json
node --experimental-default-type=module scripts/replay_live_gestures.mjs captures/validation-signer02.json --window=8 --votes=6 --warmup=6 --cooldown=16
```

Preparation rejects missing rights/consent, split leakage by signer, duplicate normalized model inputs, wrong labels, bad shapes, nonfinite/empty windows and incompatible/truncated captures. It preserves the source exports and refuses output-directory overwrite. It uses exactly the live left-first selection and shared normalization; arrays are already normalized. Test feature windows are neither prepared nor evaluated. The manifest identifies missing support for all 46 targets. Letter/digit frames are replayed through the actual JS rule engine; they are not falsely presented as word-model training data.

Only after recordings and permissions have been reviewed, an optional **new candidate** can be trained from these local word recordings:

```powershell
.\.venv\Scripts\python.exe scripts/train_live_word_candidate.py --data results/live_capture_dataset_01 --out results/live_word_candidate_01 --confirm-recording-rights
```

This command was **not executed**. It revalidates hashed source exports and requires all ten words in train and validation. It trains from scratch with balanced class weights, LSTM64, dropout .4, L2 regularization, learning-rate reduction, early stopping and a separate best checkpoint selected by validation loss. Full validation classification report and accuracy/loss history are saved. It never loads restricted MS-ASL samples or baseline weights. No count threshold alone establishes sufficient training data; correlated windows are especially weak evidence.

The candidate has ten outputs and its own alphabetical labels. It is intentionally not installed into the existing 100-output loader. A reviewed deployment adapter and successful held-out validation would be needed before replacement. It also retains the old representation's single-hand limits; training it is not a promise of reliable two-hand word recognition. No automatic letter/digit model replacement is attempted.

## Verification

38 voting checks and 4 output-flow checks passed; validation scoring and new capture/sequence guard checks passed; actual translator-loop test passed for hand-loss reset, pending-response invalidation and no-hand silence. Eight capture preparation tests passed, including provenance, label mismatch, split leakage, duplicate model inputs and untouched test features. Thirty-three existing prediction/preprocessing tests passed. Scripts compiled; trainer help executed only. No webcam accuracy claim is made from automated tests.

Baseline model SHA256: `0570e8fff2f2ddb92430d621d303da3e1c0b634d13a5204cc26946025cefde4a`.
Label SHA256: `cf6677a3bb5b33a50a00220258c9db878d4e8dfa37549b8fee16a6e4bcb58b85`.

## Linked alphabet repository

Inspected https://github.com/ibukunOduntan/SignLangApp and its `sign_model.py` / `dataCollection.py`. It uses a hand bounding-box crop (20-pixel padding), aspect-preserving resizing into a white 300×300 image, and a cvzone image classifier. Its output mapping contains 24 static letters, excluding J and Z. It does not provide this project's 46-target landmark solution. README-reported metrics have not been independently verified, and its weights/data were not imported. MIT code licensing does not by itself verify training-data rights.
