#!/usr/bin/env python
"""Collect and save landmark sequences for a target word.

Usage:
    python ml_pipeline/collect_landmarks.py --word HELLO --samples 50
    python ml_pipeline/collect_landmarks.py --word I_LOVE_YOU --samples 30
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from app.ml.landmarks import HandTracker
from app.ml.preprocessing import normalize_sequence


def main():
    parser = argparse.ArgumentParser(description="Collect landmarks for a word")
    parser.add_argument("--word", required=True,
                        help="Word label (use underscores, e.g. I_LOVE_YOU)")
    parser.add_argument("--samples", type=int, default=50,
                        help="Number of sequences to collect")
    parser.add_argument("--out-dir", type=Path,
                        default=Path("ml_pipeline/datasets/processed/word"))
    parser.add_argument("--seq-len", type=int, default=30,
                        help="Frames per sequence")
    args = parser.parse_args()

    word_dir = args.out_dir / args.word.upper()
    word_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving sequences to {word_dir}")
    print(f"Collecting {args.samples} sequences of '{args.word}' ({args.seq_len} frames each)")
    print("Press ENTER when ready, then perform the sign repeatedly.")
    input("Press ENTER to start...")

    cap = cv2.VideoCapture(0)
    tracker = HandTracker()
    collected = 0
    while collected < args.samples:
        seq = []
        print(f"\n--- Sequence {collected + 1}/{args.samples} ---")
        print("  Perform the sign now...")
        for i in range(args.seq_len):
            ret, frame = cap.read()
            if not ret:
                print("  Camera read failed, skipping sequence.")
                seq = []
                break
            lm, _ = tracker.process(frame)
            if lm is not None:
                seq.append(lm)
            else:
                print(f"  [{i+1}/{args.seq_len}] No hand detected, waiting...")
                time.sleep(0.05)
            cv2.putText(frame, f"Frame {i+1}/{args.seq_len}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Collect", frame)
            if cv2.waitKey(30) & 0xFF == ord("q"):
                seq = []
                break
        if len(seq) == args.seq_len:
            seq_arr = normalize_sequence(np.array(seq))
            fname = word_dir / f"{collected:04d}.npy"
            np.save(fname, seq_arr)
            collected += 1
            print(f"  Saved {fname.name}")
        else:
            print("  Sequence incomplete, retrying.")
        time.sleep(1)

    print(f"\nDone! Collected {collected} sequences for '{args.word}'.")
    cap.release()
    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
