#!/usr/bin/env python
"""Evaluate the word-level LSTM model on the processed validation split, considering only a subset of classes (the validation set classes).

Usage:
    python -m ml_pipeline.training.evaluate_recovered --data-dir PATH [--model MODEL_PATH] [--batch-size INT]

Loads pre-processed .npy landmark sequences from the processed validation
split (the same source used by train.py), so evaluation is on the
exact same data representation that training validation used -- NOT a
re-extraction from raw .mp4 videos.
"""
import argparse
import json
import os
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

    This function is identical to ``train.load_dataset`` so that the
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
        description="Evaluate ASL word model on processed validation split (24-class subset)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml_pipeline/datasets/processed/msasl100"),
        help="Base dir holding <split>/<gloss>/<id>.npy (processed landmark "
             "sequences, same source used by train.py)",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the trained model (.keras file)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for model prediction"
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        default=Path("ml_pipeline/models/v3_24/word_labels.json"),
        help="Path to the JSON file containing the list of validation class labels (24-class V3-24 subset)",
    )
    args = parser.parse_args()

    # ---- Load the model -------------------------------------------------
    if not args.model.is_file():
        print(f"Model not found: {args.model}")
        return

    model = tf.keras.models.load_model(args.model)
    # Load validation class labels from the provided JSON file
    with open(args.labels_file) as f:
        validation_class_list = json.load(f)
    validation_label2idx = {l: i for i, l in enumerate(validation_class_list)}

    # ---- Load pre-processed .npy validation sequences --------------------
    val_dir = args.data_dir / "val"
    if not val_dir.is_dir():
        print(f"Validation directory not found: {val_dir}")
        print("Ensure --data-dir points to the processed dataset, e.g.")
        print("  python -m ml_pipeline.training.evaluate_recovered "
              "--data-dir ml_pipeline/datasets/processed/msasl100 "
              "--model results/model_A_seed42.keras")
        return

    # Load validation data restricted to the 24-class V3-24 subset
    sequences, true_label_strs = load_dataset(val_dir, allowed_labels=validation_class_list)
    if not sequences:
        print("No validation data found.")
        return

    X = np.stack(sequences)
    # We will not convert true_label_strs to indices yet; we need the validation class list.

    print(f"Evaluating {len(X)} validation samples for {len(validation_class_list)} classes.")
    print(f"Data source: {val_dir} (processed .npy landmark sequences)")
    print()

    if not SKLEARN_AVAILABLE:
        print("scikit-learn is required to compute evaluation metrics.")
        return

    # ---- Get validation class list (sorted) -----------------------------
    validation_class_list = sorted(os.listdir(val_dir))
    validation_label2idx = {l: i for i, l in enumerate(validation_class_list)}
    num_val_classes = len(validation_class_list)

    # ---- Get model's class list from the training directory -------------
    # We assume the model was trained on the training set of the same data-dir.
    train_dir = args.data_dir / "train"
    if not train_dir.is_dir():
        print(f"Training directory not found: {train_dir}")
        print("Cannot determine model's class list.")
        return
    model_class_list = sorted(os.listdir(train_dir))
    # Note: the model's output order corresponds to this sorted list.

    # ---- Predict ---------------------------------------------------------
    preds = model.predict(X, batch_size=args.batch_size, verbose=0)
    pred_model_indices = np.argmax(preds, axis=1)  # indices in model_class_list

    # Map predicted model class to validation class index, or -1 if not in validation set
    pred_label_indices = []
    for idx in pred_model_indices:
        class_name = model_class_list[idx]
        if class_name in validation_label2idx:
            pred_label_indices.append(validation_label2idx[class_name])
        else:
            pred_label_indices.append(-1)  # outside validation set

    # True label indices (0..num_val_classes-1)
    true_label_indices = [validation_label2idx[l] for l in true_label_strs]

    # ---- Metrics ---------------------------------------------------------
    # We will compute metrics for the validation classes only, treating predictions
    # outside the validation set as incorrect (they will count as false negatives
    # for the true class and not as true positives for any class).
    labels = list(range(num_val_classes))  # [0, 1, ..., num_val_classes-1]

    accuracy = accuracy_score(true_label_indices, pred_label_indices)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        true_label_indices, pred_label_indices, average="macro", zero_division=0, labels=labels
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        true_label_indices, pred_label_indices, average="weighted", zero_division=0, labels=labels
    )

    print("=== Summary ===")
    print(f"Samples evaluated: {len(X)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro Precision: {p_macro:.4f}")
    print(f"Macro Recall:    {r_macro:.4f}")
    print(f"Macro F1:        {f1_macro:.4f}")
    print(f"Weighted F1:     {f1_weighted:.4f}")
    print()

    print("=== Per-Class Metrics (for validation classes) ===")
    # We need to use the validation class names for the report.
    print(
        classification_report(
            true_label_indices, pred_label_indices, target_names=validation_class_list,
            labels=labels, zero_division=0, digits=4,
        )
    )

    print("=== Confusion Matrix (validation classes only) ===")
    cm = confusion_matrix(true_label_indices, pred_label_indices, labels=labels)
    short_names = [l[:5].ljust(6) for l in validation_class_list]
    print("      " + "".join(short_names))
    for i, row in enumerate(cm):
        print(f"{validation_class_list[i][:5].ljust(6)} " + "".join(str(v).rjust(6) for v in row))
    print()

    print("=== Top Confusion Pairs ===")
