"""Prepare MS-ASL100 data for the word-recognition LSTM.

The pipeline preserves the official MS-ASL train/validation/test splits:

    metadata -> manifest -> trimmed clips -> landmark arrays -> LSTM inputs

It deliberately does not shuffle examples between splits.  That makes
evaluation meaningful and prevents training on samples reserved for testing.

Run from the repository root::

    python -m ml_pipeline.preprocessing.prepare_dataset plan \
        --metadata-dir C:/path/to/MS-ASL
    python -m ml_pipeline.preprocessing.prepare_dataset fetch
    python -m ml_pipeline.preprocessing.prepare_dataset extract

``plan`` and ``fetch`` are resumable.  ``extract`` writes one ``.npy`` file
per video beneath ``ml_pipeline/datasets/processed/msasl100/<split>/<gloss>``.
Each array has shape ``(30, 21, 3)`` and is normalized later by the trainer.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import concurrent.futures
import threading
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import MSASL_DIR, SEQ_LEN

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Bundled FFmpeg used by yt-dlp for merging separate video/audio streams.
# yt-dlp is given the DIRECTORY (not the binary) via --ffmpeg-location.
FFMPEG_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
DATASETS_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets"
MANIFEST_DIR = DATASETS_DIR / "manifests"
DEFAULT_MANIFEST = MANIFEST_DIR / "msasl100.json"
DEFAULT_CLIPS_DIR = DATASETS_DIR / "raw" / "msasl100" / "clips"
DEFAULT_OUTPUT_DIR = DATASETS_DIR / "processed" / "msasl100"
DEFAULT_OUTPUT_DIR_V4 = DATASETS_DIR / "processed" / "msasl100_v4_24"
SPLITS = ("train", "val", "test")

# Resumable dead-URL tracker: a JSON list of manifest record IDs whose
# YouTube download failed (video removed, private, region-blocked, etc.).
# Stored inside the clips dir so it survives across runs.
DEAD_URLS_FILE = DATASETS_DIR / "raw" / "msasl100" / "clips" / "dead_urls.json"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _safe_name(value: str) -> str:
    """Create a stable directory-safe gloss name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip().upper())
    return cleaned.strip("_") or "UNKNOWN"


def _load_dead_ids(path: Path = DEAD_URLS_FILE) -> set[str]:
    """Load previously-failed clip record IDs from a JSON set file."""
    if path.is_file():
        try:
            with path.open(encoding="utf-8") as handle:
                return set(json.load(handle))
        except (json.JSONDecodeError, OSError):
            pass
    return set()


def _save_dead_ids(path: Path, dead_ids: set[str]) -> None:
    """Persist failed clip record IDs to disk for resumable fetching."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(dead_ids), indent=2), encoding="utf-8")


def _required_metadata(metadata_dir: Path) -> dict[str, Path]:
    paths = {
        "classes": metadata_dir / "MSASL_classes.json",
        **{split: metadata_dir / f"MSASL_{split}.json" for split in SPLITS},
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing MS-ASL metadata file(s): " + ", ".join(missing))
    return paths


def build_manifest(metadata_dir: Path, vocabulary_size: int, manifest_path: Path) -> dict[str, Any]:
    """Create a deterministic official-split manifest for MS-ASL100."""
    if vocabulary_size < 1 or vocabulary_size > 1000:
        raise ValueError("vocabulary_size must be between 1 and 1000")

    files = _required_metadata(metadata_dir)
    classes = _read_json(files["classes"])
    if not isinstance(classes, list) or len(classes) < vocabulary_size:
        raise ValueError("MSASL_classes.json must be an ordered list of classes")

    vocabulary = [
        {"label": index, "gloss": str(gloss), "directory": _safe_name(str(gloss))}
        for index, gloss in enumerate(classes[:vocabulary_size])
    ]
    records: list[dict[str, Any]] = []
    counts: dict[str, Counter] = {split: Counter() for split in SPLITS}

    for split in SPLITS:
        annotations = _read_json(files[split])
        for source_index, item in enumerate(annotations):
            label = item.get("label")
            if not isinstance(label, int) or label < 0 or label >= vocabulary_size:
                continue
            gloss = vocabulary[label]["gloss"]
            record_id = f"{split}_{source_index:06d}_c{label:03d}"
            records.append(
                {
                    "id": record_id,
                    "split": split,
                    "label": label,
                    "gloss": gloss,
                    "directory": vocabulary[label]["directory"],
                    "url": item.get("url", ""),
                    "start_time": float(item.get("start_time", 0.0)),
                    "end_time": float(item.get("end_time", 0.0)),
                    "signer_id": item.get("signer_id"),
                    "source_index": source_index,
                }
            )
            counts[split][gloss] += 1

    if not records:
        raise ValueError("No records found for the selected MS-ASL classes")

    manifest = {
        "dataset": "MS-ASL",
        "vocabulary_size": vocabulary_size,
        "metadata_dir": str(metadata_dir.resolve()),
        "sequence_length": SEQ_LEN,
        "vocabulary": vocabulary,
        "records": records,
        "split_counts": {split: sum(counts[split].values()) for split in SPLITS},
        "class_split_counts": {split: dict(sorted(counts[split].items())) for split in SPLITS},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}. Run the plan stage first.")
    return _read_json(path)


def _clip_path(clips_dir: Path, record: dict[str, Any]) -> Path:
    return clips_dir / record["split"] / record["directory"] / f"{record['id']}.mp4"


def _count_existing_clips(clips_dir: Path, records: list[dict[str, Any]]) -> Counter:
    """Count existing usable clips per class directory for the given records."""
    counts: Counter = Counter()
    for record in records:
        target = _clip_path(clips_dir, record)
        if target.is_file() and target.stat().st_size > 1024:
            counts[record["directory"]] += 1
    return counts


def _prioritize_records(
    records: list[dict[str, Any]],
    clips_dir: Path,
    dead_ids: set[str],
    skip_class_threshold: int | None,
) -> list[dict[str, Any]]:
    """Reorder records so the most-underrepresented classes are fetched first.

    * Dead URLs (record IDs in *dead_ids*) are removed.
    * When *skip_class_threshold* is set, records whose class already has
      that many or more clips on disk are skipped — we never waste requests
      on classes that already have enough samples.
    * Remaining records are sorted ascending by existing-clips-per-class,
      then by record ID for deterministic ordering.
    """
    existing_counts = _count_existing_clips(clips_dir, records)

    keep: list[dict[str, Any]] = []
    skipped_dead = skipped_threshold = 0
    for record in records:
        if record["id"] in dead_ids:
            skipped_dead += 1
            continue
        if (skip_class_threshold is not None
                and existing_counts.get(record["directory"], 0) >= skip_class_threshold):
            skipped_threshold += 1
            continue
        keep.append(record)

    if skip_class_threshold is not None or dead_ids:
        print(f"Prioritized mode: keeping {len(keep)} records "
              f"(skipped {skipped_dead} dead URLs, "
              f"{skipped_threshold} above threshold {skip_class_threshold})")

    keep.sort(key=lambda r: (existing_counts.get(r["directory"], 0), r["id"]))
    return keep


def fetch_clips(
    manifest: dict[str, Any],
    clips_dir: Path,
    split: str | None = None,
    limit: int | None = None,
    prioritize: bool = False,
    skip_class_threshold: int | None = None,
) -> None:
    """Download trimmed videos with yt-dlp; existing usable clips are retained.

    When *prioritize* is True or *skip_class_threshold* is set, records are
    reordered so under-represented classes are downloaded first and classes
    that already have >= *skip_class_threshold* clips are skipped.
    Dead URLs that previously failed are tracked in *DEAD_URLS_FILE* so they
    are not retried across runs.
    """
    records = [record for record in manifest["records"] if split is None or record["split"] == split]
    if not records:
        print("No manifest records match the requested split.")
        return

    dead_ids = _load_dead_ids()

    if prioritize or skip_class_threshold is not None:
        records = _prioritize_records(records, clips_dir, dead_ids, skip_class_threshold)

    if limit is not None:
        records = records[:limit]

    downloaded = existing = failed = 0
    # We'll use a lock for shared state
    lock = threading.Lock()
    # We'll also want to track the number of processed records for progress reporting
    stats = {'downloaded': 0, 'existing': 0, 'failed': 0, 'processed': 0}
    total = len(records)

    def process_record(record):
        output = _clip_path(clips_dir, record)
        # Check if existing valid clip (this check is safe because each record is unique)
        if output.is_file() and output.stat().st_size > 1024:
            with lock:
                stats['existing'] += 1
                stats['processed'] += 1
                if stats['processed'] % 25 == 0 or stats['processed'] == total:
                    print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                if stats['processed'] % 500 == 0:
                    _save_dead_ids(DEAD_URLS_FILE, dead_ids)
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        url = str(record["url"])
        if url and not url.startswith("http"):
            url = "https://" + url
        if not url:
            with lock:
                stats['failed'] += 1
                stats['processed'] += 1
                if stats['processed'] % 25 == 0 or stats['processed'] == total:
                    print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                if stats['processed'] % 500 == 0:
                    _save_dead_ids(DEAD_URLS_FILE, dead_ids)
            return
        command = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--ffmpeg-location",
            str(FFMPEG_DIR),
            url,
            "--download-sections",
            f"*{record['start_time']}-{record['end_time']}",
            "--format",
            "bv*[height<=480]+ba/b[height<=480]",
            "--merge-output-format",
            "mp4",
            "--no-playlist",
            "--no-part",
            "--socket-timeout", "60",
            "--retries", "3",
            "--fragment-retries", "3",
            "--quiet",
            "--output",
            str(output),
        ]
        try:
            subprocess.run(command, check=True, timeout=30)  # reduced timeout
            if output.is_file() and output.stat().st_size > 1024:
                with lock:
                    stats['downloaded'] += 1
                    stats['processed'] += 1
                    if stats['processed'] % 25 == 0 or stats['processed'] == total:
                        print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                    if stats['processed'] % 500 == 0:
                        _save_dead_ids(DEAD_URLS_FILE, dead_ids)
            else:
                with lock:
                    stats['failed'] += 1
                    dead_ids.add(record["id"])
                    stats['processed'] += 1
                    if stats['processed'] % 25 == 0 or stats['processed'] == total:
                        print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                    if stats['processed'] % 500 == 0:
                        _save_dead_ids(DEAD_URLS_FILE, dead_ids)
        except (subprocess.SubprocessError, OSError):
            with lock:
                stats['failed'] += 1
                dead_ids.add(record["id"])
                stats['processed'] += 1
                if stats['processed'] % 25 == 0 or stats['processed'] == total:
                    print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                if stats['processed'] % 500 == 0:
                    _save_dead_ids(DEAD_URLS_FILE, dead_ids)

    # Use ThreadPoolExecutor with max_workers=4
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        # Submit all tasks
        futures = [executor.submit(process_record, record) for record in records]
        # Wait for all to complete
        for future in concurrent.futures.as_completed(futures):
            # We already handled results in process_record, just ensure no exception
            try:
                future.result()
            except Exception as e:
                # Should not happen because we caught exceptions in process_record
                with lock:
                    stats['failed'] += 1
                    stats['processed'] += 1
                    # Optionally log the error
                    # print(f"Unexpected error: {e}")
                    if stats['processed'] % 25 == 0 or stats['processed'] == total:
                        print(f"[{stats['processed']}/{total}] downloaded={stats['downloaded']} existing={stats['existing']} failed={stats['failed']}")
                    if stats['processed'] % 500 == 0:
                        _save_dead_ids(DEAD_URLS_FILE, dead_ids)

    # Update the outer variables for the final print
    downloaded = stats['downloaded']
    existing = stats['existing']
    failed = stats['failed']
    # Save dead IDs after all processing
    _save_dead_ids(DEAD_URLS_FILE, dead_ids)
    print(f"Finished: downloaded={downloaded}, existing={existing}, failed={failed}")


def _sample_landmarks(video_path: Path, tracker, sequence_length: int) -> np.ndarray | None:
    """Extract detected frames and resample them uniformly to one sequence."""
    capture = cv2.VideoCapture(str(video_path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            landmarks, _ = tracker.process(frame)
            if landmarks is not None and landmarks.shape == (21, 3):
                frames.append(landmarks.astype(np.float32))
    finally:
        capture.release()
    if len(frames) < max(5, sequence_length // 3):
        return None
    indices = np.linspace(0, len(frames) - 1, sequence_length).round().astype(int)
    return np.stack([frames[index] for index in indices]).astype(np.float32)


def _sample_landmarks_v4(
    video_path: Path, tracker, sequence_length: int,
) -> np.ndarray | None:
    """Extract two-hand landmark frames and build a (T, 252) V4 feature sequence.

    Uses ``HandTracker.process_two_hands`` to obtain left/right landmarks with
    explicit handedness.  Missing hands are zero-filled consistently.
    """
    capture = cv2.VideoCapture(str(video_path))
    left_frames: list[np.ndarray | None] = []
    right_frames: list[np.ndarray | None] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            hands = tracker.process_two_hands(frame)
            left_frames.append(hands["left"])
            right_frames.append(hands["right"])
    finally:
        capture.release()

    # Need at least some frames with at least one hand detected
    valid = sum(1 for l, r in zip(left_frames, right_frames) if l is not None or r is not None)
    if valid < max(5, sequence_length // 3):
        return None

    # Resample frame indices uniformly
    indices = np.linspace(0, len(left_frames) - 1, sequence_length).round().astype(int)

    # Build left/right sequences aligned to resampled indices
    def collect(frames_list):
        out = []
        for idx in indices:
            f = frames_list[idx]
            if f is not None and f.shape == (21, 3):
                out.append(f.astype(np.float32))
            else:
                out.append(np.zeros((21, 3), dtype=np.float32))
        return np.stack(out)

    left_seq = collect(left_frames)
    right_seq = collect(right_frames)

    # Build (30, 252) features: [left_norm, right_norm, left_delta, right_delta]
    from app.ml.preprocessing import normalize_sequence_v4
    features = normalize_sequence_v4(left_seq, right_seq)
    return features.astype(np.float32)


def extract_landmarks(
    manifest: dict[str, Any],
    clips_dir: Path,
    output_dir: Path,
    split: str | None = None,
    limit: int | None = None,
    skip_dead: bool = True,
) -> None:
    """Convert downloaded clips into one sequence array per official-split sample.

    When *skip_dead* is True, records whose IDs appear in the dead-URL
    tracker (failed downloads) are skipped to avoid wasting compute.
    """
    from app.ml.landmarks import HandTracker

    records = [record for record in manifest["records"] if split is None or record["split"] == split]
    if limit is not None:
        records = records[:limit]
    if skip_dead:
        dead_ids = _load_dead_ids()
        before = len(records)
        records = [r for r in records if r["id"] not in dead_ids]
        if before - len(records) > 0:
            print(f"Skipped {before - len(records)} records with dead URLs")
    sequence_length = int(manifest.get("sequence_length", SEQ_LEN))
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    extracted = existing = missing = rejected = 0
    try:
        for number, record in enumerate(records, start=1):
            target = output_dir / record["split"] / record["directory"] / f"{record['id']}.npy"
            if target.is_file():
                existing += 1
                continue
            source = _clip_path(clips_dir, record)
            if not source.is_file():
                missing += 1
                continue
            sequence = _sample_landmarks(source, tracker, sequence_length)
            if sequence is None:
                rejected += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, sequence)
            extracted += 1
            if number % 25 == 0 or number == len(records):
                print(f"[{number}/{len(records)}] extracted={extracted} existing={existing} missing={missing} rejected={rejected}")
    finally:
        tracker.close()
    labels_path = output_dir / "labels.json"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(manifest["vocabulary"], indent=2), encoding="utf-8")
    print(f"Finished: extracted={extracted}, existing={existing}, missing={missing}, rejected={rejected}")


def extract_landmarks_v4(
    manifest: dict[str, Any],
    clips_dir: Path,
    output_dir: Path,
    split: str | None = None,
    limit: int | None = None,
    skip_dead: bool = True,
) -> None:
    """Convert downloaded clips into V4 two-hand feature sequences.

    Same manifest and split preservation as :func:`extract_landmarks`, but
    uses ``HandTracker(max_hands=2)`` and writes ``(30, 252)`` float32 arrays
    (left/right normalized landmarks + deltas) to a separate output directory.
    """
    from app.ml.landmarks import HandTracker

    records = [record for record in manifest["records"] if split is None or record["split"] == split]
    if limit is not None:
        records = records[:limit]
    if skip_dead:
        dead_ids = _load_dead_ids()
        before = len(records)
        records = [r for r in records if r["id"] not in dead_ids]
        if before - len(records) > 0:
            print(f"Skipped {before - len(records)} records with dead URLs")
    sequence_length = int(manifest.get("sequence_length", SEQ_LEN))
    tracker = HandTracker(max_hands=2, det_conf=0.5, track_conf=0.5)
    extracted = existing = missing = rejected = 0
    try:
        for number, record in enumerate(records, start=1):
            target = output_dir / record["split"] / record["directory"] / f"{record['id']}.npy"
            if target.is_file():
                existing += 1
                continue
            source = _clip_path(clips_dir, record)
            if not source.is_file():
                missing += 1
                continue
            sequence = _sample_landmarks_v4(source, tracker, sequence_length)
            if sequence is None:
                rejected += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, sequence)
            extracted += 1
            if number % 25 == 0 or number == len(records):
                print(f"[{number}/{len(records)}] extracted={extracted} existing={existing} missing={missing} rejected={rejected}")
    finally:
        tracker.close()
    labels_path = output_dir / "labels.json"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps(manifest["vocabulary"], indent=2), encoding="utf-8")
    print(f"Finished (V4): extracted={extracted}, existing={existing}, missing={missing}, rejected={rejected}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MS-ASL100 sequences for the LSTM trainer")
    subcommands = parser.add_subparsers(dest="command", required=True)

    plan_parser = subcommands.add_parser("plan", help="create the official-split MS-ASL manifest")
    plan_parser.add_argument("--metadata-dir", type=Path, default=Path(MSASL_DIR))
    plan_parser.add_argument("--vocabulary-size", type=int, default=100)
    plan_parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)

    for name, help_text in (("fetch", "download trimmed clips"), ("extract", "extract landmark sequences")):
        stage = subcommands.add_parser(name, help=help_text)
        stage.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        stage.add_argument("--split", choices=SPLITS)
        stage.add_argument("--limit", type=int, help="process at most this many manifest records")
    fetch_parser = subcommands.choices["fetch"]
    fetch_parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    fetch_parser.add_argument(
        "--prioritize", action="store_true",
        help="fetch clips for the most under-represented classes first",
    )
    fetch_parser.add_argument(
        "--skip-class-threshold", type=int, default=20,
        help="when prioritizing, skip classes that already have "
             ">= this many clips (default: 20)",
    )
    extract_parser = subcommands.choices["extract"]
    extract_parser.add_argument("--clips-dir", type=Path, default=DEFAULT_CLIPS_DIR)
    extract_parser.add_argument("--output-dir", type=Path, default=None)
    extract_parser.add_argument(
        "--feature-version", choices=["v3", "v4"], default="v3",
        help="v3: single-hand (30,21,3) raw -> (30,63); v4: two-hand (30,252)",
    )
    extract_parser.add_argument(
        "--skip-dead", action="store_true", default=True,
        help="skip records whose URLs previously failed (default: True)",
    )
    extract_parser.add_argument(
        "--no-skip-dead", dest="skip_dead", action="store_false",
        help="do not skip dead-URL records during extraction",
    )

    args = parser.parse_args()
    if args.command == "plan":
        manifest = build_manifest(args.metadata_dir, args.vocabulary_size, args.manifest)
        print(f"Manifest: {args.manifest}")
        print(f"Vocabulary: {manifest['vocabulary_size']} classes")
        print("Split counts:", manifest["split_counts"])
        return
    manifest = load_manifest(args.manifest)
    if args.command == "fetch":
        fetch_clips(
            manifest,
            args.clips_dir,
            args.split,
            args.limit,
            prioritize=args.prioritize,
            skip_class_threshold=args.skip_class_threshold if args.prioritize else None,
        )
    else:
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = (
                DEFAULT_OUTPUT_DIR_V4
                if getattr(args, "feature_version", "v3") == "v4"
                else DEFAULT_OUTPUT_DIR
            )
        if getattr(args, "feature_version", "v3") == "v4":
            extract_landmarks_v4(
                manifest,
                args.clips_dir,
                output_dir,
                args.split,
                args.limit,
                skip_dead=getattr(args, "skip_dead", True),
            )
        else:
            extract_landmarks(
                manifest,
                args.clips_dir,
                output_dir,
                args.split,
                args.limit,
                skip_dead=getattr(args, "skip_dead", True),
            )


if __name__ == "__main__":
    main()
