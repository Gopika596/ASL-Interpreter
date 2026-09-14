#!/usr/bin/env python
"""Evaluate the word-level LSTM model on the processed validation split.

Usage:
    python -m ml_pipeline.training.evaluate [--data-dir PATH] [--batch-size INT]

Loads pre-processed .npy landmark sequences from the processed validation
split (the same source used by train_v3_24.py), so evaluation is on the
exact same data representation that training validation used -- NOT a
re-extraction from raw .mp4 videos.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from app.ml.preprocessing import normalize_sequence, pad_sequence


def _missing_sklearn_metric(*args, **kwargs):
    raise ImportError("scikit-learn is required to compute evaluation metrics.")


try:
    from sklearn.metrics import (
        accuracy_score,
        precision_recall_fscore_support,
        classification_report,
        confusion_matrix,
    )
    SKLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover
    accuracy_score = _missing_sklearn_metric
    precision_recall_fscore_support = _missing_sklearn_metric
    classification_report = _missing_sklearn_metric
    confusion_matrix = _missing_sklearn_metric
    SKLEARN_AVAILABLE = False


def load_dataset(data_dir: Path, allowed_labels=None):
    """Walk *data_dir* and return (sequences, labels).

    *data_dir* is expected to contain one subdirectory per gloss, each holding
    per-sample .npy landmark arrays of shape ``(30, 21, 3)`` (produced by
    ``prepare_dataset.py extract``).  Every sequence is normalized exactly
    once to ``(30, 63)`` via ``normalize_sequence`` and padded to 30 frames.

    If *allowed_labels* is provided, only those gloss subdirectories are loaded.

    This function is identical to ``train_v3_24.load_dataset`` so that the
    evaluator and trainer consume the exact same file format and processing.
    """
    sequences, labels = [], []
    for word_dir in sorted(data_dir.iterdir()):
        if not word_dir.is_dir():
            continue
        word = word_dir.name
        if allowed_labels is not None and word not in allowed_labels:
            continue
        for npy_file in sorted(word_dir.glob("*.npy")):
            seq = np.load(npy_file)
            if seq.shape[0] < 5:
                continue
            seq = pad_sequence(normalize_sequence(seq), max_len=30)
            sequences.append(seq)
            labels.append(word)
    return sequences, labels


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ASL word model on processed validation split"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml_pipeline/datasets/processed/msasl100"),
        help="Base dir holding <split>/<gloss>/<id>.npy (processed landmark "
             "sequences, same source used by train_v3_24.py)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for model prediction"
    )
    args = parser.parse_args()

    # ---- Load the v3_24 model and labels ---------------------------------
    model_path = Path("ml_pipeline/models/v3_24/word_model.keras")
    labels_path = Path("ml_pipeline/models/v3_24/word_labels.json")
    if not model_path.is_file() or not labels_path.is_file():
        print(f"Model or labels not found: {model_path}, {labels_path}")
        print("Train the v3_24 model first.")
        return

    model = tf.keras.models.load_model(model_path)
    with open(labels_path) as f:
        labels = json.load(f)
    label2idx = {l: i for i, l in enumerate(labels)}
    idx2label = {i: l for i, l in enumerate(labels)}
    num_classes = len(labels)

    # ---- Load pre-processed .npy validation sequences --------------------
    # Use the SAME data source and loading path as train_v3_24.py.
    val_dir = args.data_dir / "val"
    if not val_dir.is_dir():
        print(f"Validation directory not found: {val_dir}")
        print("Ensure --data-dir points to the processed dataset, e.g.")
        print("  python -m ml_pipeline.training.evaluate "
              "--data-dir ml_pipeline/datasets/processed/msasl100")
        return

    # Restrict to the 24 model classes (same as train_v3_24.py's vocab_24).
    allowed_labels = set(labels)
    sequences, true_label_strs = load_dataset(val_dir, allowed_labels=allowed_labels)

    if not sequences:
        print("No validation data found for the model's classes.")
        return

    X = np.stack(sequences)
    y_true = np.array([label2idx[l] for l in true_label_strs])

    print(f"Evaluating {len(X)} validation samples for {num_classes} classes.")
    print(f"Data source: {val_dir} (processed .npy landmark sequences)")
    print()

    if not SKLEARN_AVAILABLE:
        print("scikit-learn is required to compute evaluation metrics.")
        return

    # ---- Predict ---------------------------------------------------------
    preds = model.predict(X, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(preds, axis=1)

    # ---- Metrics ---------------------------------------------------------
    accuracy = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print("=== Summary ===")
    print(f"Samples evaluated: {len(X)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro Precision: {p_macro:.4f}")
    print(f"Macro Recall:    {r_macro:.4f}")
    print(f"Macro F1:        {f1_macro:.4f}")
    print(f"Weighted F1:     {f1_weighted:.4f}")
    print()

    print("=== Per-Class Metrics ===")
    labels_indices = list(range(num_classes))
    print(
        classification_report(
            y_true, y_pred, target_names=labels, labels=labels_indices,
            zero_division=0, digits=4,
        )
    )

    print("=== Confusion Matrix ===")
    cm = confusion_matrix(y_true, y_pred, labels=labels_indices)
    short_names = [l[:5].ljust(6) for l in labels]
    print("      " + "".join(short_names))
    for i, row in enumerate(cm):
        print(f"{labels[i][:5].ljust(6)} " + "".join(str(v).rjust(6) for v in row))
    print()

    print("=== Top Confusion Pairs ===")
    confusion_pairs = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confusion_pairs.append(
                    (labels[i], labels[j], int(cm[i, j]), int(cm[i, :].sum()))
                )
    confusion_pairs.sort(key=lambda x: x[2], reverse=True)
    for true_label, pred_label, count, support in confusion_pairs[:15]:
        print(
            f"  {true_label} -> {pred_label}: {count} / {support} "
            f"({count / support * 100:.1f}%)"
        )
    if not confusion_pairs:
        print("  No misclassifications found.")


if __name__ == "__main__":
    main()