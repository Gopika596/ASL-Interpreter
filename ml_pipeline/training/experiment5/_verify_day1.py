#!/usr/bin/env python
"""Verify Day 1 batch landmarks for Experiment 5.

Loads the day1_200_plan.json, checks each intended landmark file:
- Exists
- Is a numpy array of shape (30, 21, 3) and dtype float32
- All values finite
- Non-degenerate (some variation and not all zeros)

Prints a summary of success/failure counts.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1" / "day1_200_plan.json"

def rel(p: Path) -> str:
    """Return path relative to ROOT for cleaner output."""
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)

def verify_landmark_array(array: np.ndarray) -> tuple[bool, str]:
    """Verify a landmark array meets expectations.
    
    Returns (ok, reason) where ok is True if all checks pass.
    """
    # Check shape
    if array.shape != (30, 21, 3):
        return False, f"shape {array.shape} != (30, 21, 3)"
    # Check dtype
    if array.dtype != np.float32:
        return False, f"dtype {array.dtype} != float32"
    # Check finiteness
    if not np.isfinite(array).all():
        return False, "contains non-finite values (NaN or Inf)"
    # Check non-degenerate: not all zeros and has some temporal and spatial variation
    abs_sum = np.abs(array).sum()
    if abs_sum == 0:
        return False, "all values are zero"
    # Standard deviation across landmarks for each frame, then average over frames
    frame_std = array.reshape(30, -1).std(axis=1).mean()
    if frame_std <= 1e-6:
        return False, f"frame_std too small: {frame_std}"
    # Mean absolute difference between consecutive frames
    frame_diff = np.abs(np.diff(array, axis=0)).mean()
    if frame_diff <= 1e-9:
        return False, f"frame_diff too small: {frame_diff}"
    return True, "OK"

def main() -> int:
    if not PLAN_PATH.is_file():
        print(f"ERROR: Plan file not found: {rel(PLAN_PATH)}")
        return 1
    try:
        plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        print(f"ERROR: Failed to parse plan file: {e}")
        return 1

    print(f"Verifying {len(plan)} landmarks from day 1 batch...")
    print(f"Plan: {rel(PLAN_PATH)}")
    print()

    success = 0
    failure = 0
    failure_details = []

    for idx, entry in enumerate(plan, start=1):
        record_id = entry["record_id"]
        class_dir = entry["class_directory"]
        intended_path = Path(entry["intended_landmark_path"])
        # Make path absolute if it's not already
        if not intended_path.is_absolute():
            intended_path = ROOT / intended_path

        if not intended_path.is_file():
            failure += 1
            failure_details.append((record_id, "file missing"))
            print(f"[{idx:3d}/{len(plan)}] {record_id}: MISSING")
            continue

        try:
            array = np.load(intended_path)
        except Exception as e:
            failure += 1
            failure_details.append((record_id, f"load error: {e}"))
            print(f"[{idx:3d}/{len(plan)}] {record_id}: LOAD FAILED - {e}")
            continue

        ok, reason = verify_landmark_array(array)
        if ok:
            success += 1
            print(f"[{idx:3d}/{len(plan)}] {record_id}: OK")
        else:
            failure += 1
            failure_details.append((record_id, reason))
            print(f"[{idx:3d}/{len(plan)}] {record_id}: FAIL - {reason}")

    print()
    print(f"Results: {success} succeeded, {failure} failed out of {len(plan)}")
    if failure > 0:
        print("\nFailures:")
        for record_id, reason in failure_details:
            print(f"  {record_id}: {reason}")
        return 1
    else:
        print("All landmarks verified successfully.")
        return 0

if __name__ == "__main__":
    sys.exit(main())