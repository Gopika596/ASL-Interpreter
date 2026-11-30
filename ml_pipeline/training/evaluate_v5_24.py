#!/usr/bin/env python
"""Evaluate V5 on the validation split only."""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

FEATURE_DIM_V5 = 260


def main():
    parser = argparse.ArgumentParser(description="Evaluate V5 on validation data")
    parser.add_argument("--data-dir", type=Path, default=Path("ml_pipeline/datasets/processed/msasl100_v5_24"))
    parser.add_argument("--model", type=Path, default=Path("ml_pipeline/models/v5_24/word_model.keras"))
    parser.add_argument("--labels", type=Path, default=Path("ml_pipeline/models/v5_24/word_labels.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    label2idx = {label: index for index, label in enumerate(labels)}
    files = sorted((args.data_dir / "val").glob("*/*.npy"))
    X = np.stack([np.load(path) for path in files])
    if X.shape[1:] != (30, FEATURE_DIM_V5) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError(f"invalid validation tensor: shape={X.shape}, dtype={X.dtype}")
    y = np.array([label2idx[path.parent.name] for path in files])
    model = tf.keras.models.load_model(str(args.model))
    prediction = np.argmax(model.predict(X, batch_size=args.batch_size, verbose=0), axis=1)
    accuracy = accuracy_score(y, prediction)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y, prediction, labels=list(range(len(labels))), average="macro", zero_division=0
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        y, prediction, labels=list(range(len(labels))), average="weighted", zero_division=0
    )
    print(f"Samples: {len(X)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro precision: {macro_p:.4f}")
    print(f"Macro recall: {macro_r:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print("Per-class metrics:")
    print(classification_report(y, prediction, labels=list(range(len(labels))),
                                target_names=labels, zero_division=0, digits=4))
    matrix = confusion_matrix(y, prediction, labels=list(range(len(labels))))
    pairs = sorted(
        ((int(matrix[i, j]), labels[i], labels[j])
         for i in range(len(labels)) for j in range(len(labels))
         if i != j and matrix[i, j]), reverse=True
    )
    print("Top confusion pairs:")
    for count, actual, predicted in pairs[:10]:
        print(f"{actual} -> {predicted}: {count}")


if __name__ == "__main__":
    main()
