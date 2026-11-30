#!/usr/bin/env python
"""Diagnose per-frame hand detection on a clip, to judge frame boundaries."""
import sys
from pathlib import Path

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from app.ml.landmarks import HandTracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "northtexas_day4"

for name in sys.argv[1:]:
    p = RAW / name
    cap = cv2.VideoCapture(str(p))
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    hits = []
    n = 0
    sizes = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        lm, _ = tracker.process(frame)
        hits.append(lm is not None and lm.shape == (21, 3))
        if lm is not None and lm.shape == (21, 3):
            w = lm[:, 0].max() - lm[:, 0].min()
            h = lm[:, 1].max() - lm[:, 1].min()
            sizes.append((float(w), float(h)))
    cap.release()
    tracker.close()
    h = np.array(hits)
    print(f"\n{name}: {n} frames, detected {h.sum()} ({h.mean():.1%})")
    # longest contiguous run of detected frames
    best = cur = 0
    best_end = cur_end = 0
    for i, v in enumerate(h):
        if v:
            cur += 1
            cur_end = i
            if cur > best:
                best, best_end = cur, i
        else:
            cur = 0
    start = best_end - best + 1
    print(f"  longest detected run: frames {start}-{best_end} ({best} frames)")
    print(f"  hand bbox mean w={np.mean([s[0] for s in sizes]):.3f} "
          f"h={np.mean([s[1] for s in sizes]):.3f} (normalised units)")
    # detection map
    print("  map: " + "".join("#" if v else "." for v in h))
