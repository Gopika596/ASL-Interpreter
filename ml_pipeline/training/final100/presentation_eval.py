"""Validation-only threshold/vote calibration and one-shot final test report.

This script reads the frozen FINAL100 model. It never trains or writes model
files. Temporal candidates are evaluated on progressively longer prefixes of
each labeled 30-frame validation example, padded using the existing training
preprocessing contract. The report records this proxy explicitly because the
cache has one sequence per sign attempt rather than live response streams.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL_PATH = ROOT / "ml_pipeline/models/final100/word_model.keras"
LABELS_PATH = ROOT / "ml_pipeline/models/final100/word_labels.json"
MANIFEST_PATH = ROOT / "ml_pipeline/datasets/manifests/msasl100.json"
DATA_ROOT = ROOT / "ml_pipeline/datasets/processed/msasl100"
TEST_OUTPUT = ROOT / "results/final100_presentation_test_2026-11-12.json"
PREFIX_FRAMES = (6, 10, 14, 18, 22, 26, 30)
PRIORITY_WORDS = (
    "SORRY", "TEACHER", "TIRED", "WANT", "YELLOW", "FISH", "KNOW",
    "WHEN", "WHITE", "HERE", "BORED", "PLEASE", "BOOK", "COUSIN",
    "WHO", "BIRD", "BROTHER", "AGAIN",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_validate_labels():
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    vocabulary = manifest["vocabulary"]
    manifest_labels = [entry["directory"] for entry in vocabulary]
    manifest_indices = [entry["label"] for entry in vocabulary]
    expected = sorted(manifest_labels)
    checks = {
        "model_output_count": len(labels),
        "manifest_class_count": len(manifest_labels),
        "indices_are_contiguous_0_to_99": sorted(manifest_indices) == list(range(100)),
        "labels_are_unique": len(labels) == len(set(labels)),
        "labels_match_manifest_classes": set(labels) == set(manifest_labels),
        "output_index_order_matches_training_class_order": labels == expected,
        "index_mapping": [
            {"model_index": i, "label": label,
             "manifest_label_index": next(
                 entry["label"] for entry in vocabulary
                 if entry["directory"] == label
             )}
            for i, label in enumerate(labels)
        ],
    }
    if not all(value for key, value in checks.items()
               if key != "index_mapping"):
        raise RuntimeError("100-class label mapping failed verification")
    return labels, checks


def load_split(split: str, labels: list[str]):
    from app.ml.preprocessing import normalize_sequence, pad_sequence

    samples, truth, sample_ids = [], [], []
    split_dir = DATA_ROOT / split
    for path in sorted(split_dir.rglob("*.npy")):
        label = path.parent.name
        if label not in labels:
            raise RuntimeError(f"unmapped class folder: {path}")
        sequence = np.load(path, allow_pickle=False).astype(np.float32)
        if sequence.ndim != 3 or sequence.shape[1:] != (21, 3):
            if sequence.ndim != 2 or sequence.shape[1] != 63:
                raise RuntimeError(f"unexpected feature shape: {path}: {sequence.shape}")
        if not np.isfinite(sequence).all():
            raise RuntimeError(f"non-finite features: {path}")
        # Match c99 training and inference: normalize frames, then pad/trim.
        features = normalize_sequence(sequence)
        features = pad_sequence(features, max_len=30)
        if features.shape != (30, 63) or not np.isfinite(features).all():
            raise RuntimeError(f"preprocessing contract failed: {path}")
        samples.append(features)
        truth.append(labels.index(label))
        sample_ids.append(path.stem)
    if not samples:
        raise RuntimeError(f"no sequences found under {split_dir}")
    return (np.stack(samples).astype(np.float32), np.asarray(truth, dtype=np.int64),
            sample_ids)


def vote_attempt(prefix_probs: np.ndarray, threshold: float, window: int,
                 required: int, margin_threshold: float, labels: list[str]):
    votes: list[str] = []
    observations = prefix_probs[-1:] if window == 1 else prefix_probs
    for probs in observations:
        index = int(np.argmax(probs))
        top2 = np.partition(probs, -2)[-2:]
        margin = float(np.max(top2) - np.min(top2))
        if (float(probs[index]) + 1e-7 >= threshold
                and margin >= margin_threshold):
            votes.append(labels[index])
            votes = votes[-window:]
        if len(votes) == window:
            counts = {label: votes.count(label) for label in set(votes)}
            winner, count = max(counts.items(), key=lambda item: item[1])
            if count >= required:
                return winner
    return None


def candidate_requirements(window: int):
    return sorted({math.ceil(window / 2), math.ceil(0.67 * window),
                   math.ceil(0.8 * window), window})


def evaluate(prefix_probs: np.ndarray, y: np.ndarray, labels: list[str],
             thresholds: list[float]):
    candidates = []
    for window in (1, 3, 5, 7):
        for required in candidate_requirements(window):
            for threshold in thresholds:
              for margin_threshold in (0.0, 0.025, 0.05, 0.1, 0.15, 0.2):
                output = [vote_attempt(item, threshold, window, required,
                                       margin_threshold, labels)
                          for item in prefix_probs]
                accepted = [i for i, label in enumerate(output) if label is not None]
                correct = sum(labels[int(y[i])] == output[i] for i in accepted)
                incorrect = len(accepted) - correct
                candidates.append({
                    "window": window,
                    "required_agreement": required,
                    "confidence_threshold": round(threshold, 4),
                    "margin_threshold": margin_threshold,
                    "rule": "full_sequence_confidence_and_margin"
                    if window == 1 else "prefix_vote_with_per_prefix_confidence_and_margin",
                    "accepted": len(accepted),
                    "coverage": len(accepted) / len(y),
                    "correct_displayed": correct,
                    "incorrect_displayed": incorrect,
                    "display_precision": correct / len(accepted) if accepted else 0.0,
                })
    eligible = [item for item in candidates
                if item["accepted"] >= 10 and item["display_precision"] >= 0.80]
    if not eligible:
        eligible = [item for item in candidates
                    if item["accepted"] >= 5 and item["display_precision"] >= 0.75]
    if not eligible:
        eligible = [item for item in candidates if item["accepted"] > 0]
    if not eligible:
        raise RuntimeError("no nonzero-coverage presentation candidate")
    selected = max(eligible, key=lambda item: (
        item["coverage"], item["display_precision"],
        -item["window"], item["required_agreement"],
        item["confidence_threshold"],
    ))
    return selected, candidates


def summarize_selected(prefix_probs: np.ndarray, y: np.ndarray,
                       sample_ids: list[str], labels: list[str], selected: dict):
    outputs = [vote_attempt(item, selected["confidence_threshold"],
                            selected["window"], selected["required_agreement"],
                            selected.get("margin_threshold", 0.0), labels)
               for item in prefix_probs]
    per_class = {}
    for label in PRIORITY_WORDS:
        index = labels.index(label)
        sample_indexes = [i for i, truth in enumerate(y) if int(truth) == index]
        accepted_indexes = [i for i in sample_indexes if outputs[i] is not None]
        correct = sum(outputs[i] == label for i in accepted_indexes)
        per_class[label] = {
            "support": len(sample_indexes),
            "accepted": len(accepted_indexes),
            "correct_displayed": correct,
            "incorrect_displayed": len(accepted_indexes) - correct,
            "display_precision": correct / len(accepted_indexes)
            if accepted_indexes else None,
            "coverage": len(accepted_indexes) / len(sample_indexes)
            if sample_indexes else None,
            "sample_ids": [sample_ids[i] for i in sample_indexes],
        }
    return outputs, per_class


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--config", type=Path,
                        help="JSON validation-selected configuration; required for test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.split == "test":
        if not args.config or not args.config.exists():
            raise SystemExit("test evaluation requires a saved validation-selected config")
        if TEST_OUTPUT.exists():
            raise SystemExit(f"test evaluation already recorded at {TEST_OUTPUT}")
        selected = json.loads(args.config.read_text(encoding="utf-8"))["selected_config"]
    else:
        selected = None

    labels, mapping = load_and_validate_labels()
    import tensorflow as tf

    weights_before = sha256(MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH)
    if model.output_shape[-1] != 100:
        raise RuntimeError(f"model output must be 100, got {model.output_shape}")
    X, y, sample_ids = load_split(args.split, labels)

    if args.split == "test":
        # Claim the single test pass immediately before the only model
        # prediction call over test inputs. A failed run remains auditable.
        TEST_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        TEST_OUTPUT.write_text(json.dumps({"status": "running"}, indent=2),
                               encoding="utf-8")

    # Full sequence predictions supply standard top-1/top-5 metrics.
    full_probs = model.predict(X, batch_size=32, verbose=0)
    top1 = np.argmax(full_probs, axis=1)
    top5 = np.argsort(full_probs, axis=1)[:, -5:]
    raw_correct = top1 == y
    raw_top5_correct = np.asarray([int(label) in row for label, row in zip(y, top5)])

    if args.split == "val":
        # Progressive prefixes provide within-sequence temporal observations
        # from validation data, padded/masked to the model input contract.
        from app.ml.preprocessing import pad_sequence
        prefix_batch, prefix_owners = [], []
        for owner, sequence in enumerate(X):
            for prefix_index, frames in enumerate(PREFIX_FRAMES):
                prefix_batch.append(pad_sequence(sequence[:frames], max_len=30))
                prefix_owners.append((owner, prefix_index))
        prefix_probs_flat = model.predict(
            np.stack(prefix_batch), batch_size=64, verbose=0
        )
        prefix_probs = np.zeros((len(X), len(PREFIX_FRAMES), 100), dtype=np.float32)
        for (owner, prefix_index), probs in zip(prefix_owners, prefix_probs_flat):
            prefix_probs[owner, prefix_index] = probs
        if not np.allclose(prefix_probs[:, -1, :], full_probs, atol=1e-5):
            raise RuntimeError(
                "full-sequence prefix predictions do not match direct inference"
            )
    else:
        # The selected window=1 policy consumes the direct full-sequence
        # scores above. No test-set threshold/window candidates are evaluated.
        prefix_probs = full_probs[:, None, :]

    thresholds = [round(value, 2) for value in np.arange(0.20, 0.951, 0.025)]
    if args.split == "val":
        selected, candidates = evaluate(prefix_probs, y, labels, thresholds)
    else:
        candidates = []
    if selected is None:
        selected = json.loads(args.config.read_text(encoding="utf-8"))["selected_config"]
    outputs, priority = summarize_selected(
        prefix_probs, y, sample_ids, labels, selected
    )
    accepted = [i for i, label in enumerate(outputs) if label is not None]
    displayed_correct = sum(labels[int(y[i])] == outputs[i] for i in accepted)
    summary = {
        "split": args.split,
        "samples": len(y),
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "model_sha256": weights_before,
        "model_sha256_after": sha256(MODEL_PATH),
        "weights_unchanged": weights_before == sha256(MODEL_PATH),
        "label_mapping": mapping,
        "preprocessing": (
            "normalize_sequence then pad_sequence to 30x63; progressive prefixes "
            "6,10,14,18,22,26,30 evaluated on validation only"
            if args.split == "val" else
            "normalize_sequence then pad_sequence to 30x63; full 30-frame input"
        ),
        "model_predict_batches": 2 if args.split == "val" else 1,
        "temporal_proxy_note": (
            "Each validation example contributes progressively longer prefixes of its own 30-frame sequence. "
            "This measures within-attempt prefix consensus, not live repeated WebSocket-response cadence."
            if args.split == "val" else
            "No test-set prefix or voting-rule search was performed; one full-sequence forward pass per attempt."
        ),
        "selected_config": {
            key: selected[key] for key in (
                "window", "required_agreement", "confidence_threshold",
                "margin_threshold", "rule",
            )
        },
        "validation_selected_candidate": (
            {key: selected[key] for key in (
                "accepted", "coverage", "correct_displayed",
                "incorrect_displayed", "display_precision",
            )} if args.split == "test" else None
        ),
        "selection_policy": {
            "primary": "maximize validation attempt coverage at >=80% displayed precision with at least 10 accepted attempts",
            "fallback": "if no primary candidate exists, maximize coverage at >=75% precision with at least 5 accepted attempts",
            "selected_from_validation_only": args.split == "val",
        },
        "raw_top1_accuracy": float(np.mean(raw_correct)),
        "raw_top1_correct": int(np.sum(raw_correct)),
        "raw_top5_accuracy": float(np.mean(raw_top5_correct)),
        "displayed_precision": displayed_correct / len(accepted) if accepted else None,
        "accepted_attempts": len(accepted),
        "attempt_coverage": len(accepted) / len(y),
        "incorrect_displayed_words": len(accepted) - displayed_correct,
        "correctly_displayed_words": displayed_correct,
        "top1_correct_but_rejected": int(sum(raw_correct[i] for i in range(len(y))
                                              if outputs[i] is None)),
        "per_priority_word": priority,
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.split == "test":
        TEST_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("label_mapping", "candidates", "per_priority_word")},
                     indent=2))
    print("priority_words=" + json.dumps(priority, sort_keys=True))
    if args.split == "val":
        print("top_candidates=" + json.dumps(sorted(
            candidates,
            key=lambda item: (item["display_precision"], item["coverage"]),
            reverse=True,
        )[:25], indent=2))


if __name__ == "__main__":
    main()
