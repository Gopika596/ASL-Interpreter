#!/usr/bin/env python
"""Detailed finger-extension analysis for the a0OwnQEGBYs NURSE clip (MS-ASL train).

Determines which specific fingers are extended in each frame, and scans a
wider window (108s-122s) around the manifest-annotated sign to catch any
two-hand configurations that might indicate HELP.
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "_nurse_dl_test/a0OwnQEGBYs.f134.mp4"
OUT = ROOT / "_nurse_verify_probe"

START, END = 113.867, 118.2
WIDE_START, WIDE_END = 108.0, 122.0

def finger_status(hand):
    """Return [thumb, index, middle, ring, pinky] extended booleans."""
    wrist = hand[0]
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    result = []
    for t, p in zip(tips, pips):
        d_tip = np.linalg.norm(hand[t] - wrist)
        d_pip = np.linalg.norm(hand[p] - wrist)
        result.append(d_tip > d_pip * 1.08)
    return result

from app.ml.landmarks import HandTracker
tracker = HandTracker(max_hands=2, det_conf=0.3, track_conf=0.3)

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
w_start = int(WIDE_START * fps)
w_end = int(WIDE_END * fps)
print(f"fps={fps:.1f} wide_window={WIDE_START}-{WIDE_END}s frames={w_start}-{w_end}")

finger_names = ["thumb", "index", "middle", "ring", "pinky"]
all_frames = []
sig_frames = []
patterns = {}
two_hand_anywhere = False

for i in range(w_start, w_end + 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if not ret:
        continue
    lm, _ = tracker.process(frame)
    if lm is not None and lm.shape == (42, 3):
        two_hand_anywhere = True
        h0 = lm[:21]
        h1 = lm[21:]
        f0 = finger_status(h0)
        f1 = finger_status(h1)
        print(f"  f{i} ({i/fps:.2f}s): TWO HANDS | h0: {dict(zip(finger_names,f0))} | h1: {dict(zip(finger_names,f1))}")
    elif lm is not None and lm.shape == (21, 3):
        f = finger_status(lm)
        all_frames.append((i, f, lm.copy()))
    tracker.close() if False else None

cap.release()
tracker.close()

print(f"\n--- Wide window summary ---")
print(f"Two hands detected anywhere (108-122s): {two_hand_anywhere}")
print(f"One-hand detections: {len(all_frames)}")

# Finger extension patterns
if all_frames:
    print("\n--- Finger extension patterns (one-hand frames) ---")
    patterns = {}
    for i, f, lm in all_frames:
        key = tuple(f)
        patterns.setdefault(key, {"count": 0, "frames": []})
        patterns[key]["count"] += 1
        patterns[key]["frames"].append(i)

    for pattern, info in sorted(patterns.items(), key=lambda x: -x[1]["count"]):
        ext_names = [finger_names[j] for j in range(5) if pattern[j]]
        print(f"  {info['count']:>3d} frames: extended={ext_names}")

    print("\n--- Sign window trajectory (every 5th frame) ---")
    sig_frames = [(i,f,lm) for i,f,lm in all_frames if START <= i/fps <= END]
    for i, f, lm in sig_frames[::5]:
        wrist = lm[0, :2]
        ext = [finger_names[j] for j in range(5) if f[j]]
        print(f"  f{i} ({i/fps:.2f}s): wrist=({wrist[0]:.3f},{wrist[1]:.3f}) ext={ext}")

detail = {
    "video": "a0OwnQEGBYs", "split": "train", "signer_id": 107,
    "wide_window": [WIDE_START, WIDE_END], "sign_window": [START, END],
    "fps": float(fps),
    "two_hand_anywhere": two_hand_anywhere,
    "one_hand_frames": len(all_frames),
    "finger_patterns": {str(k): v["count"] for k, v in patterns.items()},
    "sign_window_frames": [{"frame": i, "fingers": list(f),
                             "wrist_xy": [float(lm[0,0]), float(lm[0,1])]}
                            for i, f, lm in sig_frames],
}
(OUT / "nurse_finger_analysis.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
print(f"\nSaved to {OUT}/nurse_finger_analysis.json")
