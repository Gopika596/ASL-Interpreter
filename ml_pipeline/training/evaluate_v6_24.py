#!/usr/bin/env python
"""Evaluate the V6 two-hand word model on the processed validation split.

Usage:
    python -m ml_pipeline.training.evaluate_v4_24 [--data-dir PATH] [--batch-size INT]

Loads pre-processed .npy V6 feature sequences (30, 261) from the processed
validation split — the same source used by train_v4_24.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from app.utils.constants import FEATURE_DIM_V4
FEATURE_DIM_V6 = FEATURE_DIM_V4 + 9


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
except ImportError:
    accuracy_score = _missing_sklearn_metric
    precision_recall_fscore_support = _missing_sklearn_metric
    classification_report = _missing_sklearn_metric
    confusion_matrix = _missing_sklearn_metric
    SKLEARN_AVAILABLE = False


def load_dataset_v4(data_dir: Path, allowed_labels=None):
    """Walk *data_dir* and return (sequences, labels)."""
    sequences, labels = [], []
    for word_dir in sorted(data_dir.iterdir()):
        if not word_dir.is_dir():
            continue
        word = word_dir.name
        if allowed_labels is not None and word not in allowed_labels:
            continue
        for npy_file in sorted(word_dir.glob("*.npy")):
            seq = np.load(npy_file)
            if seq.shape != (30, FEATURE_DIM_V4 + 9):
                raise ValueError(
                    f"V4 sequence {npy_file} has shape {seq.shape}; "
                    f"expected (30, {FEATURE_DIM_V4})"
                )
            if seq.shape[0] < 5:
                continue
            sequences.append(seq)
            labels.append(word)
    return sequences, labels


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate V4 two-hand word model on processed validation split"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml_pipeline/datasets/processed/msasl100_v6_24"),
        help="Base dir holding <split>/<gloss>/<id>.npy (V6, 261-dim)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_path = Path("ml_pipeline/models/v6_24/word_model.keras")
    labels_path = Path("ml_pipeline/models/v6_24/word_labels.json")
    if not model_path.is_file() or not labels_path.is_file():
        print(f"V4 model or labels not found: {model_path}, {labels_path}")
        print("Train the V4 model first (model not trained yet per requirements).")
        return

    with open(labels_path) as f:
        labels = json.load(f)
    label2idx = {l: i for i, l in enumerate(labels)}
    num_classes = len(labels)

    val_dir = args.data_dir / "val"
    if not val_dir.is_dir():
        print(f"Validation directory not found: {val_dir}")
        return

    allowed_labels = set(labels)
    sequences, true_label_strs = load_dataset_v4(val_dir, allowed_labels=allowed_labels)
    if not sequences:
        print("No validation data found for the model's classes.")
        return

    X = np.stack(sequences)
    y_true = np.array([label2idx[l] for l in true_label_strs])

    print(f"Evaluating {len(X)} validation samples for {num_classes} classes.")
    print(f"Data source: {val_dir} (V6 processed .npy, 261-dim)")
    print(f"Feature shape: {X.shape}")
    print()

    if not SKLEARN_AVAILABLE:
        print("scikit-learn is required to compute evaluation metrics.")
        return

    model = tf.keras.models.load_model(str(model_path))
    preds = model.predict(X, batch_size=args.batch_size, verbose=0)
    y_pred = np.argmax(preds, axis=1)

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


if __name__ == "__main__":
    main()
