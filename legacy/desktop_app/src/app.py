"""Real-time ASL translator application.

Pipeline: camera -> MediaPipe hand landmarks -> classifier (trained model
if available, otherwise built-in rules) -> stabilized text -> speech.

Run with:  py main.py run

Controls:
    SPACE     add a space (new word)
    BACKSPACE delete last character
    ENTER     speak the sentence aloud
    C         clear the sentence
    T         toggle auto-speak on every committed gesture
    Q / ESC   quit
"""
import json
import os
import time
from collections import deque

import cv2
import numpy as np

import config
from src.collector import open_camera
from src.gestures import GestureStabilizer, classify_rule, normalize_landmarks
from src.hand_tracker import HandTracker
from src.tts import Speaker

HELP_LINES = [
    "SPACE gap | BACKSPACE delete | ENTER speak",
    "C clear  | T auto-speak      | Q quit",
]


def load_model():
    """Load the trained Keras model + labels if they exist."""
    try:
        from tensorflow import keras
    except ImportError:
        return None, None
    if not (
        os.path.exists(config.MODEL_PATH) and os.path.exists(config.LABELS_PATH)
    ):
        return None, None
    try:
        model = keras.models.load_model(config.MODEL_PATH)
        with open(config.LABELS_PATH) as f:
            labels = json.load(f)
        return model, labels
    except Exception as exc:
        print(f"Could not load trained model ({exc}); using rules mode.")
        return None, None


def wrap_text(text, width):
    """Greedy word-wrap; keeps only the last few lines for display."""
    words, lines, cur = text.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > width:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    if cur:
        lines.append(cur)
    return lines[-3:] if lines else [""]


def run():
    model, labels = load_model()
    mode = "MODEL" if model is not None else "RULES"

    tracker = HandTracker(
        det_conf=config.MIN_DET_CONF, track_conf=config.MIN_TRACK_CONF
    )
    stabilizer = GestureStabilizer(
        window=config.SMOOTH_WINDOW,
        votes=config.COMMIT_VOTES,
        cooldown=config.COOLDOWN_FRAMES,
    )
    speaker = Speaker()
    cap = open_camera()

    sentence = ""
    current, conf = "--", 0.0
    autospeak = False
    fps_hist = deque(maxlen=30)
    last_t = time.time()

    print("=" * 62)
    print("REAL-TIME ASL SIGN LANGUAGE TRANSLATOR")
    print(f"Recognition mode : {mode}")
    if mode == "RULES":
        print("Built-in rules recognize: A B D F I L V W Y 5 THUMBS UP")
        print("For the full alphabet, collect data and train your own model:")
        print("   py main.py collect   ->   py main.py train")
    print("Controls:", HELP_LINES[0], "|", HELP_LINES[1])
    print("=" * 62)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Camera frame unavailable - exiting.")
                break
            frame = cv2.flip(frame, 1)  # mirror view feels natural
            h, w = frame.shape[:2]

            lms, results = tracker.process(frame)
            tracker.draw(frame, results)

            label = None
            if lms is not None:
                feats = normalize_landmarks(lms)
                conf = 0.0

                if model is not None:
                    try:
                        probs = model.predict(feats[None, ...], verbose=0)[0]
                        idx = int(np.argmax(probs))
                        conf = float(probs[idx])
                        if conf >= config.CONF_THRESHOLD:
                            label = labels[idx]
                    except Exception as exc:
                        print(f"Model prediction failed ({exc}); switching to rules.")
                        model = None
                        mode = "RULES"

                if model is None:
                    label = classify_rule(feats)

                current = label if label else "..."

                committed = stabilizer.update(label)
                if committed:
                    if committed == "THUMBS UP":
                        sentence += " [THUMBS UP] "
                    else:
                        sentence += committed
                    if autospeak:
                        speaker.say(committed)
            else:
                current, conf = "no hand", 0.0
                stabilizer.clear()

            # ---- HUD overlay ----
            now = time.time()
            fps_hist.append(1.0 / max(1e-6, now - last_t))
            last_t = now
            fps = sum(fps_hist) / len(fps_hist)

            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 90), (20, 20, 20), -1)
            cv2.rectangle(overlay, (0, h - 110), (w, h), (20, 20, 20), -1)
            frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

            cv2.putText(
                frame, f"Mode: {mode}  FPS: {fps:.0f}", (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
            )
            sign_txt = f"Sign: {current}"
            if conf:
                sign_txt += f"  ({conf * 100:.0f}%)"
            cv2.putText(
                frame, sign_txt, (12, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
            )
            auto_txt = "AUTO-SPEAK ON" if autospeak else "auto-speak off (T)"
            cv2.putText(
                frame, auto_txt, (w - 300, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 200, 255) if autospeak else (150, 150, 150), 2,
            )

            for i, line in enumerate(wrap_text(sentence if sentence else "(hold a pose to start typing)", 46)):
                cv2.putText(
                    frame, line, (12, h - 78 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2,
                )
            cv2.putText(
                frame, HELP_LINES[0] + "  |  " + HELP_LINES[1], (12, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1,
            )

            cv2.imshow("ASL Real-Time Translator", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord(" "):
                sentence += " "
            elif key in (8, 127):  # Backspace
                sentence = sentence[:-1]
            elif key in (13, 10):  # Enter
                speaker.say(sentence)
            elif key == ord("c"):
                sentence = ""
            elif key == ord("t"):
                autospeak = not autospeak
    finally:
        cap.release()
        tracker.close()
        speaker.close()
        cv2.destroyAllWindows()

    print("Session ended. Final sentence:")
    print(sentence)

