#!/usr/bin/env python
"""Extract external sign language videos to raw landmarks for final100 pipeline.

This script produces RAW landmarks with shape (30, 21, 3). 
DO NOT normalize here - normalization is done by app.ml.preprocessing.normalize_sequence
during training/inference (same as existing pipeline).

Usage:
    python ml_pipeline/scripts/extract_external.py \
        --video path/to/video.mp4 \
        --class WHO \
        --split train \
        --start 1.2 \
        --end 4.5 \
        --ext-id ext_abc123
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.core.config import SEQ_LEN
from app.ml.landmarks import HandTracker

MANIFEST_PATH = ROOT / "ml_pipeline" / "datasets" / "external" / "manifests" / "external_index.json"
OUTPUT_DIR = ROOT / "ml_pipeline" / "datasets" / "external" / "processed"  # will be moved to processed/msasl100_external by convention
# But per requirements, save raw .npy files tracked in manifest; training integration separate
EXTERNAL_RAW_DIR = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100_external"


def load_final100_labels() -> set:
    labels_path = ROOT / "ml_pipeline" / "models" / "final100" / "word_labels.json"
    with open(labels_path, encoding="utf-8") as f:
        labels = json.load(f)
    return set(labels)


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {
        "schema_version": 1,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "updated_at": datetime.utcnow().isoformat() + "Z",
        "samples": []
    }


def save_manifest(manifest: dict) -> None:
    manifest["updated_at"] = datetime.utcnow().isoformat() + "Z"
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def extract_raw_landmarks(video_path: Path, start_sec: float | None, end_sec: float | None, 
                          sequence_length: int = SEQ_LEN) -> np.ndarray | None:
    """Extract raw hand landmarks (30, 21, 3) using same approach as pipeline.
    Does NOT normalize - normalization happens later via normalize_sequence.
    """
    # Match v3 MS-ASL extraction: single-hand mode, take first detected hand
    hand_tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    frames = []
    
    capture = cv2.VideoCapture(str(video_path))
    try:
        if start_sec is not None and start_sec > 0:
            capture.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if end_sec is not None:
                # estimate current time
                pos_msec = capture.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec / 1000.0 > end_sec + 0.01:  # small tolerance
                    break
            landmarks, _ = hand_tracker.process(frame)
            if landmarks is not None and landmarks.shape == (21, 3):
                frames.append(landmarks.astype(np.float32))
    finally:
        capture.release()
        hand_tracker.close()
    
    if not frames:
        return None
    
    if len(frames) < max(5, sequence_length // 3):
        return None
    
    # Sample to exactly sequence_length frames (same as pipeline)
    indices = np.linspace(0, len(frames) - 1, sequence_length).round().astype(int)
    seq = np.stack([frames[index] for index in indices]).astype(np.float32)
    return seq


def main():
    parser = argparse.ArgumentParser(description="Extract external video to raw landmarks (30,21,3)")
    parser.add_argument("--video", required=True, type=Path, help="Path to video file")
    parser.add_argument("--class", dest="target_class", required=True, help="Target class/gloss from final100")
    parser.add_argument("--split", required=True, choices=["train", "val"], help="Dataset split")
    parser.add_argument("--start", type=float, default=None, help="Start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="End time in seconds")
    parser.add_argument("--ext-id", dest="ext_id", default=None, help="External sample ID (auto-generated if not provided)")
    parser.add_argument("--source-type", default="other", choices=["youtube", "recorded", "other"])
    parser.add_argument("--source-url", default="", help="Source URL or path")
    parser.add_argument("--license", default="", help="License/source information")
    parser.add_argument("--signer", default="", help="Signer if known")
    parser.add_argument("--handedness", default="unknown", choices=["left", "right", "both", "unknown"])
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing files")
    
    args = parser.parse_args()
    
    final100_labels = load_final100_labels()
    if args.target_class not in final100_labels:
        print(f"ERROR: Class '{args.target_class}' not in final100 vocabulary", file=sys.stderr)
        sys.exit(1)
    
    video_path = args.video.resolve()
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)
    
    # Prevent writing to protected dirs
    forbidden = [ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100", 
                 ROOT / "ml_pipeline" / "datasets" / "processed" / "final100",
                 ROOT / "ml_pipeline" / "models" / "final100"]
    for f in forbidden:
        if str(video_path).startswith(str(f)):
            print(f"ERROR: Cannot write to protected directory: {f}", file=sys.stderr)
            sys.exit(1)
    
    ext_id = args.ext_id or f"ext_{uuid4().hex[:12]}"
    
    # Check uniqueness
    manifest = load_manifest()
    existing_ids = {s["ext_id"] for s in manifest.get("samples", [])}
    if ext_id in existing_ids:
        print(f"ERROR: ext_id '{ext_id}' already exists", file=sys.stderr)
        sys.exit(1)
    
    print(f"Extracting from {video_path}")
    print(f"Class: {args.target_class}, Split: {args.split}, Time: {args.start} - {args.end}")
    
    seq = extract_raw_landmarks(video_path, args.start, args.end, SEQ_LEN)
    if seq is None:
        print("ERROR: Failed to extract valid landmarks (insufficient hands detected)", file=sys.stderr)
        sys.exit(1)
    
    if seq.shape != (SEQ_LEN, 21, 3):
        print(f"ERROR: Invalid shape {seq.shape}, expected ({SEQ_LEN}, 21, 3)", file=sys.stderr)
        sys.exit(1)
    
    if seq.dtype != np.float32:
        seq = seq.astype(np.float32)
    
    # Save to external processed dir
    out_dir = EXTERNAL_RAW_DIR / args.split / args.target_class
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{ext_id}.npy"
    
    if out_path.exists():
        print(f"ERROR: Output already exists: {out_path}", file=sys.stderr)
        sys.exit(1)
    
    if args.dry_run:
        print(f"DRY RUN: Would save to {out_path} with shape {seq.shape}, dtype {seq.dtype}")
        sys.exit(0)
    
    np.save(out_path, seq)
    print(f"Saved raw landmarks: {out_path} shape={seq.shape}")
    
    # Update manifest
    sample = {
        "ext_id": ext_id,
        "class": args.target_class,
        "split": args.split,
        "source_type": args.source_type,
        "source_url_or_path": str(video_path),
        "license/source_information": args.license,
        "signer": args.signer or None,
        "start_sec": args.start,
        "end_sec": args.end,
        "handedness": args.handedness,
        "raw_landmark_path": str(out_path.relative_to(ROOT)),
        "shape": list(seq.shape),
        "extraction_timestamp": datetime.utcnow().isoformat() + "Z",
        "extraction_configuration/version": {
            "script": "ml_pipeline/scripts/extract_external.py",
            "hand_tracker": "app.ml.landmarks.HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)",
            "sequence_length": SEQ_LEN,
            "sampled_with": "np.linspace"
        },
        "review_status": "pending",
        "sign_correctness": None,
        "quality": None,
        "duplicate_status": "unchecked"
    }
    manifest["samples"].append(sample)
    save_manifest(manifest)
    print(f"Updated manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
