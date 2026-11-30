"""ASL Translator - Web version (Flask backend + browser frontend).

Architecture:
    Browser: webcam -> MediaPipe HandLandmarker (JS/WASM, 2 hands)
             -> asl_engine.js classifies everything client-side
             (letters A-Y, digits 0-9, motion signs, two-hand signs)
    Server:  serves the page, the MS-ASL dashboard, and an optional
             LSTM word-model endpoint (/api/predict_word).

Run:
    .venv\\Scripts\\python.exe web_server.py
Then open http://127.0.0.1:5000 in Chrome or Edge.
"""
import os

# Silence TensorFlow / oneDNN start-up spam BEFORE anything imports TF.
# These are warnings, not errors -- but they look alarming in a terminal,
# so a professional tool keeps its console clean.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import json
import logging
import sqlite3
import threading
import time
import webbrowser

from sign_dictionary import DICTIONARY

# The native-Windows "no TF GPU" notice comes through the python-side
# tensorflow logger, which C++ env vars do not affect.
logging.getLogger("tensorflow").setLevel(logging.ERROR)

# used by load_model to keep the TF import chatty-free
import contextlib
import io


import numpy as np
from flask import Flask, jsonify, request, send_from_directory

import config
from src.gestures import classify_rule, normalize_landmarks

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
RULE_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L",
                "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W",
                "X", "Y"]
RULE_NUMBERS = [str(d) for d in range(10)]
RULE_EXTRA = ["THUMBS UP", "I LOVE YOU"]


def load_model():
    """Load trained Keras models only when their files exist.

    TensorFlow is imported lazily here: if nothing has been trained yet,
    the server starts instantly with zero TF noise in the terminal.
    """
    def _load(path, labels_path):
        if not (os.path.exists(path) and os.path.exists(labels_path)):
            return None, None
        try:
            # TF prints its native-Windows GPU notice to stderr during
            # import -- before any logger can be configured. Swallow just
            # the import chatter; genuine failures still raise below.
            with contextlib.redirect_stderr(io.StringIO()):
                from tensorflow import keras
            logging.getLogger("tensorflow").setLevel(logging.ERROR)
            model = keras.models.load_model(path)
            with open(labels_path) as f:
                return model, json.load(f)
        except Exception as exc:                      # corrupted file etc.
            print(f"  (!) skipping model {path}: {exc}")
            return None, None

    static = _load(config.MODEL_PATH, config.LABELS_PATH)
    words = _load(config.WORD_MODEL_PATH, config.WORD_LABELS_PATH)
    return static[0], static[1], words[0], words[1]


app = Flask(__name__, static_folder=None)
# Always serve the latest HTML/JS/CSS -- stale cached scripts caused
# "mismatched UI" bugs during development.
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

# Models load in a BACKGROUND thread (see refresh_models below) so the
# web page is served within ~1 second instead of waiting for TensorFlow.
MODEL = LABELS = WORD_MODEL = WORD_LABELS = None
MODE = "RULES"
WORD_MODE = None


def refresh_models():
    """Load Keras models without blocking server start-up."""
    global MODEL, LABELS, WORD_MODEL, WORD_LABELS, MODE, WORD_MODE
    t0 = time.time()
    MODEL, LABELS, WORD_MODEL, WORD_LABELS = load_model()
    MODE = "MODEL" if MODEL is not None else MODE
    WORD_MODE = "MODEL" if WORD_MODEL is not None else None
    if WORD_MODEL is not None:
        print(f"[models] word LSTM ready ({len(WORD_LABELS)} words, "
              f"{time.time() - t0:.1f}s)")
    else:
        print(f"[models] no trained model files found "
              f"({time.time() - t0:.1f}s)")



@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/<path:filename>")
def assets(filename):
    return send_from_directory(WEB_DIR, filename)


@app.route("/api/status")
def status():
    return jsonify(
        mode=MODE,
        labels=RULE_LETTERS + RULE_NUMBERS + RULE_EXTRA,
        letter_labels=RULE_LETTERS,
        number_labels=RULE_NUMBERS,
        word_mode=WORD_MODE,
        words=WORD_LABELS or [],
        seq_len=config.SEQ_LEN,
        word_conf_threshold=config.WORD_CONF_THRESHOLD,
        word_smooth_window=config.WORD_SMOOTH_WINDOW,
        word_commit_votes=config.WORD_COMMIT_VOTES,
        word_cooldown_frames=config.WORD_COOLDOWN_FRAMES,
        conf_threshold=config.CONF_THRESHOLD,
        smooth_window=config.SMOOTH_WINDOW,
        commit_votes=config.COMMIT_VOTES,
        cooldown_frames=config.COOLDOWN_FRAMES,
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    raw = data.get("landmarks")
    if (
        not isinstance(raw, list)
        or len(raw) != 21
        or any(not isinstance(p, list) or len(p) != 3 for p in raw)
    ):
        return jsonify(error="landmarks must be a list of 21 [x,y,z] points"), 400

    feats = normalize_landmarks(np.asarray(raw, dtype=np.float32))
    label, conf = None, 0.0

    if MODEL is not None:
        probs = MODEL.predict(feats[None, ...], verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf >= config.CONF_THRESHOLD:
            label = str(LABELS[idx])
    else:
        mode = (data.get("mode") or "LETTERS").upper()
        if mode not in ("LETTERS", "NUMBERS"):
            mode = "LETTERS"
        label = classify_rule(feats, mode=mode)
        conf = 1.0 if label else 0.0

    return jsonify(label=label, confidence=round(conf, 4), mode=MODE,
                   active_mode=mode)


@app.route("/api/predict_word", methods=["POST"])
def predict_word():
    """Classify a rolling window of landmarks as a dynamic word/phrase.

    Body: {"sequence": [SEQ_LEN][21][3]}  (oldest -> newest frames)
    """
    if WORD_MODEL is None:
        return jsonify(error="no word model trained yet"), 503

    data = request.get_json(silent=True) or {}
    seq = data.get("sequence")
    if (
        not isinstance(seq, list)
        or len(seq) != config.SEQ_LEN
        or any(
            not isinstance(fr, list)
            or len(fr) != 21
            or any(not isinstance(p, list) or len(p) != 3 for p in fr)
            for fr in seq
        )
    ):
        return jsonify(error=f"sequence must be {config.SEQ_LEN} frames of "
                             "21 [x,y,z] points"), 400

    feats = np.stack(
        [normalize_landmarks(np.asarray(fr, dtype=np.float32)) for fr in seq]
    )[None, ...]  # (1, SEQ_LEN, 63)

    probs = WORD_MODEL.predict(feats, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = str(WORD_LABELS[idx]) if conf >= config.WORD_CONF_THRESHOLD else None
    return jsonify(label=label, confidence=round(conf, 4), mode=WORD_MODE)


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(ROOT_DIR, "data", "msasl_clips")
PLAN_PATH = os.path.join(CLIPS_DIR, "plan.json")

# ---- full-stack storage: SQLite sign dictionary -------------------------
DB_PATH = os.path.join(config.DATA_DIR, "asl.sqlite")


def init_db():
    """Create + seed the sign dictionary on first start (stdlib sqlite3)."""
    os.makedirs(config.DATA_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS signs("
        "label TEXT PRIMARY KEY, category TEXT NOT NULL, howto TEXT NOT NULL)"
    )
    count = con.execute("SELECT COUNT(*) FROM signs").fetchone()[0]
    if count == 0:
        con.executemany(
            "INSERT INTO signs(label, category, howto) VALUES(?, ?, ?)",
            [(s["label"], s["category"], s["how"]) for s in DICTIONARY],
        )
    con.commit()
    con.close()


@app.get("/api/dictionary")
def api_dictionary():
    """Every supported sign, optionally filtered by ?q= search text."""
    q = (request.args.get("q") or "").strip().lower()

    signs = []
    try:
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                "SELECT label, category, howto FROM signs "
                "ORDER BY category, label"
            ).fetchall()
            signs = [dict(r) for r in rows]
        finally:
            con.close()
    except sqlite3.Error:
        # DB not seeded yet -> fall back to the in-code dictionary so the
        # panel is NEVER unavailable.
        signs = [dict(s) for s in DICTIONARY]

    if q:
        signs = [
            s for s in signs
            if q in s["label"].lower()
            or q in s["howto"].lower()
            or q in s["category"].lower()
        ]
    return jsonify(count=len(signs), signs=signs)




@app.route("/api/dataset_status")
def dataset_status():
    """Live MS-ASL pipeline progress for the dashboard."""
    import glob

    planned = 0
    if os.path.exists(PLAN_PATH):
        try:
            with open(PLAN_PATH) as f:
                planned = len(json.load(f))
        except Exception:
            pass
    downloaded = len(glob.glob(os.path.join(CLIPS_DIR, "*.mp4")))

    words = 0
    seqs = 0
    if os.path.isdir(config.RAW_SEQ_DIR):
        for fp in glob.glob(os.path.join(config.RAW_SEQ_DIR, "*.npy")):
            try:
                seqs += int(len(np.load(fp)))
                words += 1
            except Exception:
                pass
    return jsonify(
        planned=planned,
        downloaded=downloaded,
        words=words,
        sequences=seqs,
    )


if __name__ == "__main__":
    init_db()
    print("[db] sign dictionary ready "
          f"({len(DICTIONARY)} signs at {DB_PATH})")
    print("=" * 60)
    print("ASL TRANSLATOR - WEB SERVER")
    print("Starting web interface... (page opens automatically)")
    # Keras/TF models load in the background; the HTTP listener binds
    # immediately so the page never shows ERR_CONNECTION_REFUSED.
    threading.Thread(target=refresh_models, daemon=True).start()
    threading.Timer(2.5, lambda: webbrowser.open("http://127.0.0.1:5000")
                    ).start()

    try:
        app.run(host="127.0.0.1", port=5000, debug=False)
    except OSError:
        # Most common cause: another copy of this server is already up.
        print("")
        print("! Could not start: port 5000 is already in use.")
        print("  If an ASL Translator window is already open, just use")
        print("  http://127.0.0.1:5000 in your browser -- it is live.")
        print("  Otherwise close that other program and run this again.")
        print("")