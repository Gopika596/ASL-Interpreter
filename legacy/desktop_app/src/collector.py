"""Collect hand-landmark samples for each gesture label to build a dataset.

Usage:
    py main.py collect                 (interactive: type labels one by one)
    py main.py collect --label A       (collect directly for one label)
    py main.py collect --label A --samples 400
"""
import os

import cv2
import numpy as np

import config
from src.gestures import FEATURE_DIM, normalize_landmarks
from src.hand_tracker import HandTracker


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Close other apps using the camera and retry."
        )
    return cap


def _label_path(label):
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)
    return os.path.join(config.RAW_DIR, f"{safe}.npy")


def _load_existing(path):
    if os.path.exists(path):
        arr = np.load(path)
        if arr.ndim == 2 and arr.shape[1] == FEATURE_DIM:
            return arr
    return np.zeros((0, FEATURE_DIM), dtype=np.float32)


def capture_label(cap, tracker, label, target):
    """Record `target` samples of `label`. SPACE starts a 3s countdown; ESC aborts."""
    path = _label_path(label)
    data = _load_existing(path)

    phase = "idle"  # idle -> countdown -> recording -> done
    countdown_end = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        lms, results = tracker.process(frame)
        tracker.draw(frame, results)

        now = cv2.getTickCount() / cv2.getTickFrequency()
        h, w = frame.shape[:2]

        if phase == "idle":
            msg = f"[{label}] press SPACE to record {target} samples | ESC: skip"
        elif phase == "countdown":
            remaining = int(np.ceil(countdown_end - now))
            if remaining <= 0:
                phase = "recording"
                msg = f"[{label}] RECORDING - hold the pose steady!"
            else:
                msg = f"[{label}] starting in {remaining}..."
        elif phase == "recording":
            if lms is not None:
                data = np.vstack([data, normalize_landmarks(lms)])
                if len(data) % 25 == 0:  # save incrementally
                    np.save(path, data)
            msg = f"[{label}] {len(data)}/{target} samples"
            if len(data) >= target:
                np.save(path, data)
                phase = "done"
        else:
            msg = f"[{label}] done - total {len(data)} samples"

        cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
        cv2.putText(
            frame, msg, (10, h - 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
        )

        if phase == "countdown":
            big = str(max(1, int(np.ceil(countdown_end - now))))
            cv2.putText(
                frame, big, (w // 2 - 40, h // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 6,
            )
        if phase == "recording":
            frac = min(1.0, len(data) / target)
            cv2.rectangle(frame, (10, 10), (int(10 + (w - 20) * frac), 34), (0, 200, 0), -1)

        cv2.imshow("ASL Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC aborts this label
            np.save(path, data)
            break
        if key == ord(" ") and phase == "idle":
            countdown_end = cv2.getTickCount() / cv2.getTickFrequency() + 3.0
            phase = "countdown"
        if phase == "done":
            cv2.waitKey(1200)  # brief pause so the user sees the 'done' state
            break

    return len(_load_existing(path))


def _seq_path(word):
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in word)
    return os.path.join(config.RAW_SEQ_DIR, f"{safe}.npy")


def capture_word(cap, tracker, word, reps):
    """Record `reps` sequences of SEQ_LEN frames for a dynamic sign.

    Each repetition: 3s countdown -> hold/perform the sign while exactly
    SEQ_LEN frames with a visible hand are captured -> auto-saves.
    """
    path = _seq_path(word)
    data = _load_existing_seq(path)
    start_count = len(data)

    while len(data) - start_count < reps:
        need = reps - (len(data) - start_count)
        # --- countdown phase ---
        t_end = cv2.getTickCount() / cv2.getTickFrequency() + 3.0
        while True:
            ret, frame = cap.read()
            if not ret:
                return len(data)
            frame = cv2.flip(frame, 1)
            lms, results = tracker.process(frame)
            tracker.draw(frame, results)
            now = cv2.getTickCount() / cv2.getTickFrequency()
            remaining = int(np.ceil(t_end - now))
            h, w = frame.shape[:2]
            msg = (f"[{word}] rep {len(data) + 1}/{reps} | "
                   f"starting in {max(remaining, 0)}... perform the sign")
            cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
            cv2.putText(frame, msg, (10, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if remaining <= 0:
                break
            cv2.imshow("ASL Data Collector", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                np.save(path, np.asarray(data, dtype=np.float32)) if data else None
                return len(data)

        # --- capture exactly SEQ_LEN frames with a visible hand ---
        seq = []
        while len(seq) < config.SEQ_LEN:
            ret, frame = cap.read()
            if not ret:
                return len(data)
            frame = cv2.flip(frame, 1)
            lms, results = tracker.process(frame)
            tracker.draw(frame, results)
            h, w = frame.shape[:2]
            if lms is not None:
                seq.append(normalize_landmarks(lms))
            done = len(seq)
            cv2.rectangle(frame, (0, h - 60), (w, h), (30, 30, 30), -1)
            cv2.putText(frame,
                        f"[{word}] capturing {done}/{config.SEQ_LEN} frames",
                        (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)
            frac = done / config.SEQ_LEN
            cv2.rectangle(frame, (10, 10),
                          (int(10 + (w - 20) * frac), 34), (0, 200, 0), -1)
            cv2.imshow("ASL Data Collector", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                return len(data)
        data.append(np.stack(seq))

    arr = np.stack(data).astype(np.float32)
    np.save(path, arr)
    return len(arr)


def _load_existing_seq(path):
    if os.path.exists(path):
        arr = np.load(path)
        if arr.ndim == 3 and arr.shape[1:] == (config.SEQ_LEN, FEATURE_DIM):
            return [s for s in arr]
    return []


def collect_word_mode(cap, tracker, word, reps):
    os.makedirs(config.RAW_SEQ_DIR, exist_ok=True)
    total = capture_word(cap, tracker, word, reps)
    print(f"'{word}' now has {total} sequence samples total.")


def run_collect(label=None, samples=None, word=None, reps=None):
    os.makedirs(config.RAW_DIR, exist_ok=True)
    target = samples or config.SAMPLES_PER_LABEL
    tracker = HandTracker(det_conf=config.MIN_DET_CONF, track_conf=config.MIN_TRACK_CONF)
    cap = open_camera()

    print("=" * 62)
    print("ASL DATA COLLECTOR")
    print(f"Static letters : {target} frames per label (hold the pose).")
    print(f"Dynamic words  : {config.SEQ_SAMPLES_PER_WORD} sequences x "
          f"{config.SEQ_LEN} frames per word (perform the sign).")
    print("Tips:")
    print("  * Vary distance/angle slightly between repetitions.")
    print("  * Use good lighting and keep your whole hand visible.")
    print("=" * 62)

    try:
        first = True
        while True:
            if first and (label or word):
                lbl = (word or label or "").strip().upper()
            else:
                lbl = input(
                    "Label to collect (prefix 'w:' for a dynamic word, "
                    "blank = finish): "
                ).strip().upper()
            first = False
            if not lbl:
                break
            if lbl.startswith("W:"):
                collect_word_mode(cap, tracker, lbl[2:].strip(),
                                  reps or config.SEQ_SAMPLES_PER_WORD)
            else:
                total = capture_label(cap, tracker, lbl, target)
                print(f"'{lbl}' now has {total} samples total.")
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print("Done. Train with:  py main.py train")