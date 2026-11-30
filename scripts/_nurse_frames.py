#!/usr/bin/env python
"""Extract representative frames from the 5 unverified NURSE candidate clips
so the sign can be visually inspected against the canonical ASL NURSE form.

Canonical ASL NURSE: the dominant dictionary form is an 'N'-hand (or 'O'-hand)
tapping twice against an upturned flat palm of the other hand (the 'receiving'
hand), representing giving medication / caring for a patient. An important
negative: the HELP sign (closed hand B/O on an open upward palm) is the main
confounder and was already rejected for aslu.
"""
import json
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "ml_pipeline/datasets/raw/five_classes"
OUT = ROOT / "_nurse_frames_probe"
OUT.mkdir(exist_ok=True)

candidates = [
    ("NURSE_asldeafined_39091", RAW / "nurse_asldeafined_39091_1--1.mp4"),
    ("NURSE_signschool_39090", RAW / "nurse_signschool_39090_1--1.mp4"),
    ("NURSE_spreadthesign_39088", RAW / "nurse_spreadthesign_39088_1--1.mp4"),
    ("NURSE_startasl_39089", RAW / "nurse_startasl_39089_1--1.mp4"),
    ("NURSE_asl5200_39087", RAW / "nurse_asl5200_39087_1972-2011.mp4"),
]

for label, path in candidates:
    print("=" * 60)
    print("CLIP:", path.name)
    if not path.is_file():
        print("  MISSING on disk")
        continue
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print("  Could not open video")
        continue
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  frames={n} fps={fps:.2f} w={w} h={h} duration={n/fps:.2f}s")
    # pick up to 7 evenly spaced frames to inspect the whole clip
    picks = []
    if n > 0:
        step = max(1, n // 7)
        picks = list(range(0, n, step))[:7]
        # always include last frame
        if picks[-1] != n - 1:
            picks.append(n - 1)
    saved = []
    for i, idx in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        outpath = OUT / f"{label}_f{idx:05d}.png"
        cv2.imwrite(str(outpath), frame)
        saved.append(outpath.name)
    cap.release()
    print("  saved frames:", saved)

print()
print("Frames written to", OUT)
