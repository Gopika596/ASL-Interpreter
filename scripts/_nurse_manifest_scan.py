#!/usr/bin/env python
"""Inspect MS-ASL source JSON files for NURSE entries (label=71) and
also dump landmark stats for the on-disk unverified NURSE .npy sequences
to support a programmatic visual verification."""
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MSASL = Path("C:/Users/ASUS/Downloads/MS-ASL/MS-ASL")

# 1. MS-ASL source JSON NURSE entries
for fname, split in [("MSASL_train.json","train"),
                     ("MSASL_val.json","val"),
                     ("MSASL_test.json","test")]:
    path = MSASL / fname
    if not path.is_file():
        print(f"{fname}: not found"); continue
    data = json.loads(path.read_text(encoding="utf-8"))
    nurse = [r for r in data if r.get('label') == 71]
    print(f"\n=== {fname}: {len(data)} total, NURSE (label=71): {len(nurse)} ===")
    for r in nurse:
        print(f"  split={r.get('split','?')} url={r.get('url','')[:70]} start={r.get('start_time')} end={r.get('end_time')} signer={r.get('signer_id')} text={r.get('text','')}")

# 2. MSASL_classes.json - check class 71
cls_path = MSASL / "MSASL_classes.json"
if cls_path.is_file():
    classes = json.loads(cls_path.read_text(encoding="utf-8"))
    print(f"\n=== MSASL_classes.json: {len(classes)} classes ===")
    if isinstance(classes, list):
        for i, c in enumerate(classes):
            if i == 71 or (isinstance(c,str) and 'nurse' in c.lower()):
                print(f"  class[{i}] = {c}")
    elif isinstance(classes, dict):
        for k,v in classes.items():
            if 'nurse' in str(v).lower():
                print(f"  {k} = {v}")

# 3. Analyze the 4 unverified NURSE .npy landmark sequences
print("\n=== Landmark analysis of unverified NURSE .npy files ===")
npy_dir = ROOT / "ml_pipeline/datasets/processed/five_classes"
for f in sorted(npy_dir.glob("NURSE*.npy")):
    arr = np.load(f)
    print(f"\n  {f.name}: shape={arr.shape} dtype={arr.dtype}")
    # arr should be (T, 42) or similar - 21 keypoints * 2 (hands) or (T, 63)
    print(f"    shape details: T={arr.shape[0]} features={arr.shape[1]}")
    # Print stats per frame to see the hand movement
    # Look at the first 21 and last 21 features (two hands) if 42 features
    nfeat = arr.shape[1]
    if nfeat == 42:
        # Two hands of 21 landmarks each
        hand0 = arr[:, :21]
        hand1 = arr[:, 21:]
        print(f"    hand0 (non-dominant) mean position: x={hand0[:,:,0].mean():.3f} y={hand0[:,:,1].mean():.3f} z={hand0[:,:,2].mean():.3f}")
        print(f"    hand1 (dominant) mean position: x={hand1[:,:,0].mean():.3f} y={hand1[:,:,1].mean():.3f} z={hand1[:,:,2].mean():.3f}")
        # Check movement of dominant hand
        d = hand1
        movement = np.abs(d[1:] - d[:-1]).mean()
        print(f"    dominant hand movement/frame: {movement:.4f}")
        # Handshape proxy: distance between thumb tip (idx 4) and index tip (idx 8)
        # in normalized coords
        tip_dists = np.linalg.norm(d[:, 4] - d[:, 8], axis=1)
        print(f"    dominant thumb-index tip dist (first 10 frames): {tip_dists[:10].round(3)}")
        print(f"    dominant thumb-index tip dist (last 10 frames):  {tip_dists[-10:].round(3)}")
    elif nfeat == 63:
        # 21 landmarks * 3 (x,y,z) - single hand
        d = arr.reshape(arr.shape[0], 21, 3)
        print(f"    single hand mean position: x={d[:,:,0].mean():.3f} y={d[:,:,1].mean():.3f}")
        movement = np.abs(d[1:] - d[:-1]).mean()
        print(f"    hand movement/frame: {movement:.4f}")
        tip_dists = np.linalg.norm(d[:, 4] - d[:, 8], axis=1)
        print(f"    thumb-index tip dist (first 10): {tip_dists[:10].round(3)}")
        print(f"    thumb-index tip dist (last 10):  {tip_dists[-10:].round(3)}")
    print(f"    raw first frame first 15 vals: {arr[0,:15].round(3)}")
    print(f"    raw mid frame first 15 vals: {arr[arr.shape[0]//2,:15].round(3)}")
    print(f"    raw last frame first 15 vals: {arr[-1,:15].round(3)}")

# 4. Also check the Day5 NURSE .npy (asl5200)
print("\n=== Day5 NURSE_asl5200 .npy (reference) ===")
d5 = ROOT / "ml_pipeline/datasets/processed/acquisition_day5/NURSE_asl5200_1_jXxjd0lKE_1972.npy"
if d5.is_file():
    arr = np.load(d5)
    print(f"  shape={arr.shape} dtype={arr.dtype}")

