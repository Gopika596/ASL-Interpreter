# Sign Language Translator

Real-time sign-language recognition with a Flask API, browser client,
MediaPipe landmarks, and optional Keras models.

## Project layout

```
app/            Production backend: API, services, ML inference, schemas
frontend/       Browser UI assets
ml_pipeline/    Dataset collection, preprocessing, training, evaluation
tests/          Unit, integration, and WebSocket tests
docs/           Architecture, API, ML, and deployment documentation
scripts/        Local setup and application start commands
legacy/         Preserved superseded desktop/web implementation
```

## Run locally

```powershell
Copy-Item .env.example .env
python -m pip install -r requirements.txt
python -m app.main
```

Open `http://127.0.0.1:5000`. Run the test suite with `python -m pytest`.

## Containers

```powershell
Copy-Item .env.example .env
docker compose up --build
```

The rest of this document is historical reference for the archived legacy
implementation. The files under `app/` and `frontend/` are the maintained
full-stack application.

Real-time ASL (American Sign Language) hand-gesture recognition using a
webcam, MediaPipe hand tracking, a trainable neural network, and offline
text-to-speech. Built with **Python, OpenCV, MediaPipe, TensorFlow/Keras,
and pyttsx3** — matching the tools requested in the project brief.

## ⚡ Web app v2 — full ASL, zero-latency, dual-hand

The web pipeline (`web_server.py` + `web/`) now runs a complete recognizer
**inside the browser**: MediaPipe's HandLandmarker (2 hands) feeds
`web/asl_engine.js`, a pure-JS recognition engine, so there is no server
round-trip per frame anymore.

| Coverage | Signs |
|---|---|
| Static letters | **A–Y** (J/Z are motion) with twin disambiguation: D vs 1 via the middle-fingertip→thumb distance, U/V/H by gap + orientation, S/T/M/N/A/E/O via rotation-invariant palm-axis thumb zones, K/P/G/Q/L |
| Numbers | **0–9** one-handed counting incl. per-finger pinches 6/7/8/9 |
| Motion signs | **PLEASE / SORRY** (open palm circling clockwise vs counter-clockwise on the chest), **J**, **Z**, YES, NO, HELLO, GOODBYE, THANK YOU — every detector is *gated by handshape* so ordinary poses never trigger words |
| Two-hand signs | NAME (H-hands tapping), FRIEND (linked hooks), HELP (fist rising off a flat palm) |

Key accuracy upgrades over the old rule engine:

- finger state from **joint angles** (PIP/DIP cosines), not chain-length
  guesses — curled vs hooked vs straight stay distinct at any rotation;
- thumb zones measured along the **knuckle-row axis with height windows**
  (M/N/T survive tilting; S and E are separated by thumb height);
- `thumbOut` requires clearance from the knuckle-row **segment**, so wrapped
  thumbs (S/T/E/A) never read as L/K/thumbs-up;
- motion paths are analysed with corner-clustering (`segments`) +
  signed-orbit integration (`orbitAnalysis`) — clockwise = PLEASE,
  counter-clockwise = SORRY, exactly like real signing;
- while a gated motion builds, the static labels sharing its handshape are
  suppressed (drawing a J no longer types "I" first);
- landmarks are **exponentially smoothed** per frame (jitter-free poses and
  clean circles), motion buffers use a **solo key** so MediaPipe's
  Left/Right label flicker can no longer fragment a gesture path, and path
  sampling auto-adapts to the camera's real frame rate;
- commits are **deliberate**: ~0.4 s consistent hold + warm-up after the
  hand appears + confidence gate, and ambiguous closed poses return
  "unknown" instead of being guessed into an A.

Verify everything (no camera needed — synthetic hands):

```powershell
node scripts\test_asl_engine.mjs
```

Run it:

```powershell
.\.venv\Scripts\python.exe web_server.py     # open http://127.0.0.1:5000
```

## 1. How it works (architecture)

```
Camera (OpenCV)
     |
     v
Hand landmark detection (MediaPipe Hands) -> 21 (x,y,z) points
     |
     v
Normalization (src/gestures.py) -> translation + scale invariant features
     |
     v
Classifier
   - If a trained model exists (models/asl_model.keras) -> Keras MLP predicts the letter
   - Otherwise -> built-in rule-based classifier (works immediately, no training needed)
     |
     v
Stabilizer (src/gestures.py: GestureStabilizer) -> removes jitter, "votes"
across several frames before committing a letter (so holding a pose types
it once, not 30 times a second)
     |
     v
Sentence builder + on-screen HUD (src/app.py)
     |
     v
Text-to-Speech (pyttsx3, src/tts.py) -> speaks the sentence on demand or
automatically
```

This design lets you **run the translator immediately** using the built-in
rules (no dataset needed), and **upgrade to a trained AI model** any time by
collecting your own samples and training — which is exactly the deep
learning workflow described in the project brief (data collection ->
preprocessing -> model training -> real-time prediction -> speech output).

## 2. Project structure

```
signlang/
├── main.py               CLI entry point (run / collect / train)
├── config.py              All tunable settings in one place
├── requirements.txt       Python dependencies
├── web_server.py          Flask backend (serves web/, LSTM word API, dashboard)
├── web/
│   ├── index.html         UI (motion HUD, dual-hand badges, sign reference)
│   ├── style.css          Neon console styling
│   ├── asl_engine.js      ★ Client-side ASL engine (statics+motion+two-hand)
│   └── app.js             Camera loop, overlay drawing, sentence builder
├── scripts/
│   ├── test_alphabet.py   Python rule-engine fixture tests
│   ├── test_asl_engine.mjs★ Node fixture suite: every letter/digit/motion
│   └── msasl_prepare.py   MS-ASL vocabulary pipeline (plan/fetch/extract)
├── src/
│   ├── hand_tracker.py    MediaPipe hand detection wrapper
│   ├── gestures.py        Feature normalization, rule-based classifier, stabilizer
│   ├── collector.py       Webcam tool to record training samples
│   ├── train.py           Trains the Keras model on your recorded samples
│   ├── app.py             The real-time translator application (main UI)
│   └── tts.py             Offline text-to-speech (background thread)
├── data/raw/              Your recorded gesture samples (.npy), created by `collect`
└── models/                Trained model + label map, created by `train`
```

## 3. Setup

You already have Python 3.12 installed at `C:\Program Files\Python312`
(accessible via the `py` launcher). From the project folder run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

> If PowerShell blocks the activation script, run once as admin:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## 4. Quick start — run it right now (no training required)

```powershell
py main.py run
```

This opens your webcam. Built-in rules already recognize a practical
gesture set out of the box: **A, B, D, F, I, L, V, W, Y, 5 (open palm),
THUMBS UP**. Hold a pose steady for under a second and it gets "typed" into
the sentence at the bottom of the window.

**Controls while running:**
| Key | Action |
|-----|--------|
| SPACE | Insert a space (start a new word) |
| BACKSPACE | Delete the last character |
| ENTER | Speak the current sentence aloud |
| C | Clear the sentence |
| T | Toggle auto-speak (speak every committed letter automatically) |
| Q / ESC | Quit |

## 5. WORDS & SENTENCES — dynamic sign recognition

Real ASL is not just fingerspelling — most communication uses whole-word
signs that involve motion. This project supports them through a **sequence
model**:

```
Browser keeps a rolling buffer of the last 30 frames (~1 s) of landmarks
        |
        v
POST /api/predict_word  ->  GRU neural network (models/asl_words.keras)
        |
        v
Word stabilizer votes across frames -> confident words are appended to the
sentence AND spoken aloud automatically -> sentences emerge naturally.
```

### Record your own words

```powershell
py main.py collect --word HELLO          # records 20 sequences x 30 frames
py main.py collect --word THANK YOU      # multi-word phrases too
py main.py train                          # trains letter AND word models
py web_server.py                          # word badge shows "WORDS: n"
```

Each repetition: 3-second countdown, then perform the sign while exactly
30 frames are captured. The website lists every trained word as chips in
the sidebar and shows live word confidence below the video.

> Two demo words (WAVE, RAISE) ship pre-trained so you can see word mode
> immediately. Delete `data/raw_seq/*.npy` and retrain with real signs.

### Use the MS-ASL dataset (1000-word academic benchmark)

You already have `C:\Users\ASUS\Downloads\MS-ASL`. Convert it into training
data without downloading gigabytes of video into memory:

```powershell
py -m pip install yt-dlp
.venv\Scripts\python.exe scripts\msasl_prepare.py plan --words 50   # pick classes
.venv\Scripts\python.exe scripts\msasl_prepare.py fetch             # download clips
.venv\Scripts\python.exe scripts\msasl_prepare.py extract           # landmarks -> raw_seq
py main.py train                                                     # train everything
```

The extractor runs MediaPipe over each clip and stores only landmark
sequences (`data/raw_seq/<WORD>.npy`) — tiny files your CPU trains on in
minutes instead of the GPU-days a video CNN would need. Some YouTube links
die over time; `fetch` skips them and `extract` uses what succeeded.

### Sentences

Sentences are built by combining recognised units: signed WORDS are added
with automatic spacing and speech; fingerspelled LETTERS accumulate until
you press SPACE. Press ENTER (or Speak) anytime to voice the full sentence
in any of 8 languages via the Web Speech API.

## 6. Train your own AI model (recommended — this is the "real" deep learning part)

The rule-based classifier is a fast starting point, but for full-alphabet,
high-accuracy recognition you should collect data and train a neural
network, exactly as described in the assignment's workflow.

### Step 1 — Collect training samples

```powershell
py main.py collect
```

- It will ask you to type a label (e.g. `A`), then press **SPACE** to start
  a 3-second countdown, then hold that pose steady while it records ~300
  samples (~15–20 seconds). Press **ESC** to skip early.
- Repeat for every letter/word you want recognized (A–Z, or just the ones
  you need). Slightly vary your hand's distance/angle between sessions for
  a more robust model.
- You can also collect one label directly:
  `py main.py collect --label B --samples 300`
- Data is stored as `data/raw/<LABEL>.npy` (landmark feature vectors, not
  images — fast and lightweight).

### Step 2 — Train the model

```powershell
py main.py train
```

This trains a Keras MLP (dense neural network) on your normalized hand
landmarks, using data augmentation (random jitter + horizontal mirroring)
to improve generalization, then saves:
- `models/asl_model.keras` — the trained network
- `models/labels.json` — the label order matching model outputs

Training typically finishes in well under a minute on CPU since inputs are
small 63-dimensional landmark vectors, not raw images.

### Step 3 — Run with your trained model

```powershell
py main.py run
```

`app.py` automatically detects `models/asl_model.keras` and switches from
"RULES" mode to "MODEL" mode (shown in the on-screen HUD), using your
trained network for every prediction with a confidence threshold
(`CONF_THRESHOLD` in `config.py`) to avoid false positives.

## 7. Tuning

Open `config.py` to adjust:
- `SMOOTH_WINDOW` / `COMMIT_VOTES` / `COOLDOWN_FRAMES` — how "sticky" the
  stabilizer is before committing a letter (increase for stability,
  decrease for speed).
- `CONF_THRESHOLD` — minimum model confidence to accept a prediction.
- `SAMPLES_PER_LABEL` — default number of samples collected per label.
- `CAMERA_INDEX` — change if you have multiple webcams.

## 8. Mapping to the project brief

| Brief requirement | Implementation |
|---|---|
| Real-time hand gesture recognition using a camera | OpenCV capture + MediaPipe Hands (`src/hand_tracker.py`) |
| Translation into text and/or audio | On-screen sentence + `src/tts.py` (pyttsx3, offline) |
| Static and dynamic gestures | Static gestures fully supported now; section 8 explains extending to dynamic (motion) gestures |
| Python, OpenCV, TensorFlow/Keras | Used throughout |
| MediaPipe or custom CNN | MediaPipe for landmarks + a trainable Keras network (`src/train.py`) |
| TTS engine (gTTS/pyttsx3) | `pyttsx3`, fully offline |
| Dataset: ASL gesture datasets | `src/collector.py` builds your own labeled dataset directly from your webcam |
| Workflow: capture -> preprocess -> predict -> display/speak -> continuous update | Implemented end-to-end in `src/app.py` |

## 9. Future enhancements (from the brief) — how you'd extend this codebase

- **Multiple regional sign languages (ISL, BSL):** collect a second dataset
  folder per language and train separate models; add a language switch key
  in `app.py` that swaps which `MODEL_PATH`/`LABELS_PATH` is loaded.
- **Dynamic gestures (e.g., J, Z, words with motion):** buffer a sequence of
  landmark frames (e.g., last 30) and feed them into an LSTM/GRU model
  instead of the current single-frame MLP.
- **Multilingual output:** translate the recognized text with a translation
  API before sending it to TTS, and pick a matching pyttsx3/gTTS voice.
- **Mobile/web frontend:** the `src/gestures.py` + trained `.keras` model
  can be converted to TensorFlow Lite (`tf.lite.TFLiteConverter`) for
  Flutter/mobile, or served via a Flask/FastAPI backend for a React frontend.
- **Cloud version:** wrap `src/app.py`'s prediction logic in a REST endpoint
  (FastAPI) that accepts landmark frames from a browser-based MediaPipe.js
  client.

## 10. Troubleshooting

- **"Could not open webcam"** — close other apps (Zoom/Teams/Camera app)
  using the camera, or change `CAMERA_INDEX` in `config.py` (try 1).
- **No hand detected** — ensure good, even lighting and that your whole
  hand is inside the frame; MediaPipe struggles with strong backlight.
- **Low accuracy after training** — collect more samples per label (400–600),
  vary hand angle/distance while recording, and make sure lighting during
  `collect` matches lighting during `run`.
- **pyttsx3 has no voice on some systems** — ensure Windows Speech (SAPI5)
  voices are installed; `pyttsx3` uses SAPI5 automatically on Windows.
