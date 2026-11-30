# -*- coding: utf-8 -*-
"""Evaluate the word-level LSTM landmark-sequence model on a processed split.

Usage:
    python -m ml_pipeline.training.evaluate_custom --data-dir PATH --model-path PATH --labels-path PATH [--batch-size INT]

Evaluates on the given data directory (which should have train/ and val/ subdirectories).
Can evaluate on train or val split by specifying --split.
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
        description="Evaluate ASL word model on processed split"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Base dir holding <split>/<gloss>/<id>.npy (processed landmark sequences)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to the trained model (.keras file)",
    )
    parser.add_argument(
        "--labels-path",
        type=Path,
        required=True,
        help="Path to the labels JSON file",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val"],
        help="Split to evaluate on (default: val)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for model prediction"
    )
    args = parser.parse_args()

    # ---- Load the model and labels ---------------------------------
    if not args.model_path.is_file() or not args.labels_path.is_file():
        print(f"Model or labels not found: {model_path}, {labels_path}")
        return

    model = tf.keras.models.load_model(str(args.model_path))
    with open(args.labels_path) as f:
        labels = json.load(f)
    label2idx = {l: i for i, l in enumerate(labels)}
    idx2label = {i: l for i, l in enumerate(labels)}
    num_classes = len(labels)

    # ---- Load pre-processed .npy sequences --------------------
    data_dir = args.data_dir / args.split
    if not data_dir.is_dir():
        print(f"{args.split} directory not found: {data_dir}")
        return

    # We do not restrict to allowed labels here because we want to evaluate on all classes present in the data.
    # However, the model only knows about the labels in labels_path.
    # We will filter out any labels not in the model's label set.
    sequences, true_label_strs = load_dataset(data_dir)
    if not sequences:
        print(f"No data found in {data_dir}")
        return

    # Filter out samples whose label is not in the model's label set
    filtered_sequences = []
    filtered_labels = []
    for seq, label in zip(sequences, true_label_strs):
        if label in label2idx:
            filtered_sequences.append(seq)
            filtered_labels.append(label)
    if not filtered_sequences:
        print(f"No samples with labels in the model's label set found in {data_dir}")
        return

    X = np.stack(filtered_sequences)
    y_true = np.array([label2idx[l] for l in filtered_labels])

    print(f"Evaluating {len(X)} {args.split} samples for {num_classes} classes.")
    print(f"Data source: {data_dir} (processed .npy landmark sequences)")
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
    # Per-class metrics: ensure we get metrics for every class in the model's label set
    p_per_class, r_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    # We will return these as dictionaries for further processing
    per_class_metrics = {}
    for i, label in enumerate(labels):
        per_class_metrics[label] = {
            'precision': p_per_class[i],
            'recall': r_per_class[i],
            'f1': f1_per_class[i],
            'support': int(support_per_class[i])
        }
    # Print per-class metrics in a table format
    print("=== Per-Class Metrics ===")
    # Header
    print(f"{'Class':<15} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Support':<10}")
    print("-" * 55)
    for label in sorted(labels):
        m = per_class_metrics[label]
        print(f"{label:<15} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {m['support']:<10}")
    print()

    # Compute nonzero-F1 classes (F1 > 0)
    nonzero_f1_classes = [label for label in labels if per_class_metrics[label]['f1'] > 0]
    print(f"Nonzero-F1 classes: {len(nonzero_f1_classes)}")
    print(f"Never-predicted classes: {len([label for label in labels if per_class_metrics[label]['f1'] == 0 and per_class_metrics[label]['support'] > 0])}")
    # Note: never-predicted classes defined as classes with support > 0 but F1 == 0 (i.e., either precision or recall is 0)
    # We'll also compute classes that were never predicted at all (i.e., not in y_pred)
    predicted_labels = set(y_pred)
    never_predicted_at_all = [label for label in labels if label not in predicted_labels]
    print(f"Classes never predicted at all: {len(never_predicted_at_all)}")
    print()

    # Return the metrics as a dictionary for the caller to use
    result = {
        'accuracy': accuracy,
        'macro_f1': f1_macro,
        'weighted_f1': f1_weighted,
        'per_class_metrics': per_class_metrics,
         'nonzero_f1_classes': len(nonzero_f1_classes),
        'never_predicted_count': len([label for label in labels if per_class_metrics[label]['f1'] == 0 and per_class_metrics[label]['support'] > 0]),
        'never_predicted_at_all_count': len(never_predicted_at_all),
        'confusion_matrix': None,  # we don't need to return the full matrix
    }
    # We will print the result as JSON for the wrapper to parse
    print("=== RESULT_JSON ===")
    print(json.dumps(result))


if __name__ == "__main__":
    main()