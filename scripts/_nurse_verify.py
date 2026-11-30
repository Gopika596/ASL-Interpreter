#!/usr/bin/env python
"""Extract and verify the NURSE sign from downloaded MS-ASL train video a0OwnQEGBYs.

MS-ASL manifest: NURSE (label 71), train split, signer 107,
start_time=113.867s, end_time=118.2s.

Canonical ASL NURSE: dominant hand (often 'N' or 'O' handshape) taps /
traces around the non-dominant hand or touches the neck area (stethoscope
metaphor). Primary confounder = HELP (closed flat hand on open upward palm,
two hands, static).
"""
import sys, json
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIDEO = ROOT / "_nurse_dl_test/a0OwnQEGBYs.f134.mp4"
OUT = ROOT / "_nurse_verify_probe"
OUT.mkdir(exist_ok=True)

START, END = 113.867, 118.2

cap = cv2.VideoCapture(str(VIDEO))
fps = cap.get(cv2.CAP_PROP_FPS)
start_frame = int(START * fps)
end_frame = int(END * fps)
print(f"Video: {VIDEO.name}")
print(f"fps={fps:.1f} sign_window_frames={start_frame}-{end_frame} ({END-START:.2f}s)")

# Extract ALL frames in the sign window
frames_data = []
for i in range(start_frame, end_frame + 1):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ret, frame = cap.read()
    if not ret:
        continue
    outname = OUT / f"a0OwnQEGBYs_s107_f{i:05d}.png"
    cv2.imwrite(str(outname), frame)
    frames_data.append((i, frame))

cap.release()
print(f"Extracted {len(frames_data)} frames")

from app.ml.landmarks import HandTracker

def analyze_handshape(hand_landmarks):
    """Classify handshape from 21 landmarks.

    MediaPipe hand landmarks (21 points):
      0=wrist, 1-4=thumb (tip=4), 5-8=index (tip=8), 9-12=middle (tip=12),
      13-16=ring (tip=16), 17-20=pinky (tip=20)

    A finger is 'extended' if its tip is significantly further from the
    wrist (palm) than its PIP/DIP joint in the y direction (pointing down
    in image coords means extended).
    """
    if hand_landmarks.shape != (21, 3):
        return "unknown"
    pts = hand_landmarks[:, :2]
    wrist = pts[0]
    # For each finger, check if tip is more extended than PIP
    # Thumb: tip=4, IP=3, MCP=2
    # Index: tip=8, DIP=7, PIP=6, MCP=5
    # Middle: tip=12, DIP=11, PIP=10, MCP=9
    # Ring: tip=16, DIP=15, PIP=14, MCP=13
    # Pinky: tip=20, DIP=19, PIP=18, MCP=17

    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]  # PIP or IP for thumb

    extended = []
    for t, p in zip(finger_tips, finger_pips):
        dist_tip = np.linalg.norm(pts[t] - wrist)
        dist_pip = np.linalg.norm(pts[p] - wrist)
        extended.append(dist_tip > dist_pip * 1.08)

    # Also check thumb-index distance (O handshape: close, N handshape: index bent)
    thumb_idx_dist = np.linalg.norm(pts[4] - pts[8])
    index_middle_dist = np.linalg.norm(pts[8] - pts[12])

    num_ext = sum(extended[1:])  # exclude thumb
    thumb_ext = extended[0]

    # Classify
    if num_ext == 0 and thumb_ext:
        return "B/closed (fist/B-hand)"  # all fingers curled, thumb extended = HELP hand
    if num_ext == 0 and not thumb_ext:
        return "O/Fist (all curled)"
    if num_ext == 4 and thumb_ext and thumb_idx_dist < 0.25:
        return "O/C-hand (all extended, thumb-index close)"
    if num_ext == 3 and not thumb_ext:
        return "O/N handshape (3 fingers, thumb in)"
    if num_ext == 1 and not extended[1]:  # only middle extended, index bent
        return "N handshape (index bent)"
    if num_ext == 4:
        return "open hand (5 extended)"
    return f"partial ({num_ext} fingers extended, thumb={'ext' if thumb_ext else 'in'}, thumb_idx={thumb_idx_dist:.3f})"

def describe_two_hands(h0, h1):
    """Analyze two-hand configuration for HELP vs NURSE."""
    c0 = h0[:, :2].mean(axis=0)
    c1 = h1[:, :2].mean(axis=0)
    hand_dist = np.linalg.norm(c0 - c1)
    hs0 = analyze_handshape(h0)
    hs1 = analyze_handshape(h1)
    return hs0, hs1, hand_dist

tracker = HandTracker(max_hands=2, det_conf=0.3, track_conf=0.3)

two_hand_frames = 0
one_hand_frames = 0
results = []

for idx, frame in frames_data:
    lm, _ = tracker.process(frame)
    if lm is not None:
        if lm.shape == (42, 3):
            two_hand_frames += 1
            h0 = lm[:21]
            h1 = lm[21:]
            hs0, hs1, hd = describe_two_hands(h0, h1)
            print(f"  f{idx}: TWO hands | h0={hs0} h1={hs1} center_dist={hd:.3f}")
            results.append({"frame": idx, "hands": 2, "hand0": hs0, "hand1": hs1,
                           "center_dist": float(hd)})
        elif lm.shape == (21, 3):
            one_hand_frames += 1
            hs = analyze_handshape(lm)
            wrist = lm[0, :2]
            print(f"  f{idx}: ONE hand | {hs} | wrist_xy=({wrist[0]:.3f},{wrist[1]:.3f})")
            results.append({"frame": idx, "hands": 1, "hand0": hs,
                           "wrist_xy": [float(wrist[0]), float(wrist[1])]})
    else:
        results.append({"frame": idx, "hands": 0})

tracker.close()

print(f"\n--- Summary ---")
print(f"Total frames: {len(frames_data)}")
print(f"Two-hand frames: {two_hand_frames}")
print(f"One-hand frames: {one_hand_frames}")
print(f"No-hand frames: {len(frames_data) - two_hand_frames - one_hand_frames}")

analysis = {
    "video": "a0OwnQEGBYs",
    "split": "train",
    "signer_id": 107,
    "start_time": START, "end_time": END,
    "fps": fps,
    "total_frames": len(frames_data),
    "two_hand_frames": two_hand_frames,
    "one_hand_frames": one_hand_frames,
    "results": results,
}
(OUT / "landmark_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
print(f"Analysis saved to {OUT}/landmark_analysis.json")