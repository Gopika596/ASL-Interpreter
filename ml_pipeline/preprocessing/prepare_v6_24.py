"""Prepare V6 two-hand + face reference features without changing the locked V4 pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app.core.config import SEQ_LEN
from app.ml.landmarks import HandTracker, FaceTracker
from app.ml.preprocessing import normalize_sequence_v4

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "ml_pipeline/datasets/manifests/msasl100_v3_24.json"
DEFAULT_CLIPS = PROJECT_ROOT / "ml_pipeline/datasets/raw/msasl100/clips"
DEFAULT_V4 = PROJECT_ROOT / "ml_pipeline/datasets/processed/msasl100_v4_24"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml_pipeline/datasets/processed/msasl100_v6_24"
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


def sample_v6(video_path: Path, hand_tracker: HandTracker, face_tracker: FaceTracker,
              sequence_length: int, v4_features: np.ndarray) -> np.ndarray | None:
    """Extract hand landmarks to validate V4 consistency, then add face landmarks."""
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

    valid = sum(
        1 for left, right in zip(left_frames, right_frames)
        if left is not None or right is not None
    )
    if valid < max(5, sequence_length // 3):
        return None
    if not left_frames:
        return None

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
    detected_v4 = normalize_sequence_v4(left_seq, right_seq)
    if v4_features.shape != (sequence_length, 252):
        raise ValueError(f"expected locked V4 features with shape ({sequence_length}, 252)")
    if detected_v4.shape != v4_features.shape:
        raise ValueError("re-extracted V4 feature shape does not match locked V4 data")
    face_seq = collect(face_frames, (9,))  # zeros where missing
    return np.concatenate([v4_features, face_seq], axis=1).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare V6 two-hand + face reference MS-ASL features")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS)
    parser.add_argument("--v4-dir", type=Path, default=DEFAULT_V4)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--split", choices=("train", "val"), action="append")
    parser.add_argument("--directory", action="append",
                        help="restrict extraction to one or more class directories")
    parser.add_argument("--force", action="store_true",
                        help="regenerate existing V6 arrays from the locked V4 prefix")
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
            target = args.output_dir / record["split"] / record["directory"] / f"{record['id']}.npy"
            if target.is_file() and not args.force:
                counts["existing"] += 1
                continue
            source = clip_path(args.clips_dir, record)
            if not source.is_file():
                counts["missing"] += 1
                continue
            locked_v4 = np.load(v4_path(args.v4_dir, record))
            features = sample_v6(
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
    print(f"Finished V6: {counts}")


if __name__ == "__main__":
    main()
