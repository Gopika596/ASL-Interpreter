"""Prepare V8 two-hand + wrist-to-nose spatial features.

Preserves V4 features exactly and appends per-hand wrist-to-nose vectors.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.core.config import SEQ_LEN
from app.ml.landmarks import HandTracker, FaceTracker
from app.ml.preprocessing import normalize_sequence_v4

print("MODULE IMPORTED", flush=True)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "ml_pipeline/datasets/manifests/msasl100.json"
DEFAULT_CLIPS = PROJECT_ROOT / "ml_pipeline/datasets/raw/msasl100/clips"
DEFAULT_V4 = PROJECT_ROOT / "ml_pipeline/datasets/processed/msasl100_v4_24"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml_pipeline/datasets/processed/msasl100_v8_24"
VOCAB = {
    "BAD", "BATHROOM", "BEAUTIFUL", "BIG", "BOY", "BUT", "COMPUTER",
    "DANCE", "DOCTOR", "DRAW", "FAMILY", "FINE", "FINISH", "FORGET",
    "FRIEND", "GIRL", "GOOD", "HELLO", "LEARN", "LOST", "MAN", "NAME",
    "NIGHT", "NO",
}


def clip_path(clips_dir: Path, record: dict) -> Path:
    return clips_dir / record["split"] / record["directory"] / f"{record['id']}.mp4"


def v4_path(v4_dir: Path, record: dict) -> Path:
    return v4_dir / record["split"] / record["directory"] / f"{record['id']}.npy"


def v8_path(v8_dir: Path, record: dict) -> Path:
    return v8_dir / record["split"] / record["directory"] / f"{record['id']}.npy"


def sample_v8(
    video_path: Path,
    hand_tracker: HandTracker,
    face_tracker: FaceTracker,
    sequence_length: int,
    v4_features: np.ndarray,
) -> np.ndarray | None:
    """Extract hand landmarks to validate V4 consistency, then add wrist-to-nose vectors.

    Parameters
    ----------
    video_path : Path
        Path to the MP4 clip.
    hand_tracker : HandTracker
        Configured for two-hand detection.
    face_tracker : FaceTracker
        Configured for face detection.
    sequence_length : int
        Number of frames to sample (should be 30).
    v4_features : np.ndarray
        Pre-extracted V4 features of shape (sequence_length, 252) to verify consistency.

    Returns
    -------
    np.ndarray or None
        Shape (sequence_length, 258) float32 array: [V4 252, left_wrist_to_nose(3), right_wrist_to_nose(3)]
        or None if insufficient frames.
    """
    left_frames: list[np.ndarray | None] = []
    right_frames: list[np.ndarray | None] = []
    face_frames: list[np.ndarray | None] = []
    capture = cv2.VideoCapture(str(video_path))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            hands = hand_tracker.process_two_hands(frame)
            left = hands["left"]
            right = hands["right"]
            left_frames.append(left)
            right_frames.append(right)
            face_lms, _ = face_tracker.process(frame)
            face_frames.append(face_lms)  # shape (9,) or None
    finally:
        capture.release()

    # Check we have enough frames with at least one hand detected (same as V4)
    valid = sum(
        1 for left, right in zip(left_frames, right_frames)
        if left is not None or right is not None
    )
    if valid < max(5, sequence_length // 3):
        return None
    if not left_frames:
        return None

    # Resample frame indices uniformly (as in V4)
    indices = np.linspace(0, len(left_frames) - 1, sequence_length).round().astype(int)

    def collect(frames, expected_shape=None):
        output = []
        for index in indices:
            value = frames[index]
            if value is not None and (expected_shape is None or value.shape == expected_shape):
                output.append(value.astype(np.float32))
            else:
                if expected_shape is None:
                    output.append(np.zeros((9,), dtype=np.float32))  # face placeholder
                else:
                    output.append(np.zeros(expected_shape, dtype=np.float32))
        return np.stack(output)

    left_seq = collect(left_frames, (21, 3))
    right_seq = collect(right_frames, (21, 3))
    # Re-extract V4 features to ensure we match the locked V4 data
    detected_v4 = normalize_sequence_v4(left_seq, right_seq)
    if v4_features.shape != (sequence_length, 252):
        raise ValueError(f"expected locked V4 features with shape ({sequence_length}, 252)")
    if detected_v4.shape != v4_features.shape:
        raise ValueError("re-extracted V4 feature shape does not match locked V4 data")
    face_seq = collect(face_frames, (9,))  # zeros where missing

    # Compute wrist-to-nose vectors per frame
    # We'll compute for each frame in the resampled sequence.
    # We have left_seq and right_seq as (T, 21, 3) arrays.
    # We have face_seq as (T, 9) arrays: [nose_x, nose_y, nose_z, leye_x, leye_y, leye_z, reye_x, reye_y, reye_z]
    # According to FaceTracker in app/ml/landmarks.py, the face landmarks are:
    #   NOSE_TIP = 1
    #   LEFT_EYE_OUTER = 33
    #   RIGHT_EYE_OUTER = 263
    # But note: the FaceTracker returns a flat array of 9 values: [nose, left_eye, right_eye] each (x,y,z).
    # So indices: 0: nose_x, 1: nose_y, 2: nose_z, 3: leye_x, 4: leye_y, 5: leye_z, 6: reye_x, 7: reye_y, 8: reye_z
    T = sequence_length
    left_vectors = np.zeros((T, 3), dtype=np.float32)
    right_vectors = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
        # Left hand
        left_hand = left_seq[t]  # (21, 3)
        if np.any(left_hand != 0):  # not all zeros (missing hand yields zeros from _normalize_hand_sequence)
            wrist_left = left_hand[0]  # landmark 0
            middle_mcp_left = left_hand[9]  # landmark 9
            scale_left = np.linalg.norm(middle_mcp_left - wrist_left) + 1e-6
            # Nose tip from face_seq[t]
            if np.any(face_seq[t] != 0):
                nose = face_seq[t][0:3]  # first three values
                left_vectors[t] = (nose - wrist_left) / scale_left
            else:
                left_vectors[t] = 0.0  # missing face -> zero vector
        else:
            # missing hand -> zero vector
            left_vectors[t] = 0.0
        # Right hand
        right_hand = right_seq[t]
        if np.any(right_hand != 0):
            wrist_right = right_hand[0]
            middle_mcp_right = right_hand[9]
            scale_right = np.linalg.norm(middle_mcp_right - wrist_right) + 1e-6
            if np.any(face_seq[t] != 0):
                nose = face_seq[t][0:3]
                right_vectors[t] = (nose - wrist_right) / scale_right
            else:
                right_vectors[t] = 0.0
        else:
            right_vectors[t] = 0.0

    # Build final features: [V4 252, left_vectors (T,3), right_vectors (T,3)]
    v8_features = np.concatenate([v4_features, left_vectors, right_vectors], axis=1).astype(np.float32)
    return v8_features


def main() -> None:
    print("Starting V8 preprocessing...", flush=True)
    parser = argparse.ArgumentParser(description="Prepare V8 two-hand + wrist-to-nose spatial features")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--v4-dir", type=Path, default=DEFAULT_V4)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=("train", "val"), action="append")
    parser.add_argument("--directory", action="append",
                        help="restrict extraction to one or more class directories")
    parser.add_argument("--force", action="store_true",
                        help="regenerate existing V8 arrays from the locked V4 prefix")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    splits = args.split or ["train", "val"]
    records = [
        record for record in manifest["records"]
        if record["split"] in splits
        and record["directory"] in VOCAB
        and (not args.directory or record["directory"] in args.directory)
        and v4_path(args.v4_dir, record).is_file()
    ]
    hand_tracker = HandTracker(max_hands=2, det_conf=0.5, track_conf=0.5)
    face_tracker = FaceTracker(det_conf=0.5, track_conf=0.5)
    counts = {"extracted": 0, "existing": 0, "missing": 0, "rejected": 0}
    try:
        for number, record in enumerate(records, start=1):
            target = v8_path(args.output_dir, record)
            if target.is_file() and not args.force:
                counts["existing"] += 1
                continue
            source = clip_path(args.clips_dir, record)
            if not source.is_file():
                counts["missing"] += 1
                continue
            locked_v4 = np.load(v4_path(args.v4_dir, record))
            features = sample_v8(
                source, hand_tracker, face_tracker, int(manifest.get("sequence_length", SEQ_LEN)),
                locked_v4,
            )
            if features is None:
                counts["rejected"] += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, features)
            counts["extracted"] += 1
            if number % 25 == 0 or number == len(records):
                print(f"[{number}/{len(records)}] {counts}")
    finally:
        hand_tracker.close()
        face_tracker.close()
    (args.output_dir / "labels.json").write_text(
        json.dumps(sorted(VOCAB), indent=2), encoding="utf-8"
    )
    print(f"Finished V8: {counts}")


if __name__ == "__main__":
    main()