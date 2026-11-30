#!/usr/bin/env python
"""Train the two-hand word-level LSTM model for V6 (24-class vocab with face reference)

Usage:
    python -m ml_pipeline.training.train_v6_24 --epochs 50 --batch-size 32

Reads V4 two-hand features from `--data-dir`:

    <data-dir>/train/<gloss>/<id>.npy   (training split)
    <data-dir>/val/<gloss>/<id>.npy     (validation split, used as-is)

Each `.npy` is a pre-built (30, 252) float32 array containing
[left_norm(63), right_norm(63), left_delta(63), right_delta(63)].

The V3-24 single-hand baseline ((30, 63)) remains untouched under
ml_pipeline/datasets/processed/msasl100/ and ml_pipeline/models/v3_24/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from app.utils.constants import FEATURE_DIM_V4


VOCAB_24 = [
    "BAD", "BATHROOM", "BEAUTIFUL", "BIG", "BOY", "BUT", "COMPUTER",
    "DANCE", "DOCTOR", "DRAW", "FAMILY", "FINE", "FINISH", "FORGET",
    "FRIEND", "GIRL", "GOOD", "HELLO", "LEARN", "LOST", "MAN", "NAME",
    "NIGHT", "NO",
]


def load_dataset_v4(data_dir: Path, allowed_labels=None):
    """Walk *data_dir* and return (sequences, labels).

    Each .npy has shape (30, 261) and dtype float32.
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


def build_model(vocab_size: int, timesteps: int = 30,
                feature_dim: int = FEATURE_DIM_V4 + 9, hidden: int = 128):
    model = models.Sequential([
        layers.Masking(mask_value=0.0, input_shape=(timesteps, feature_dim)),
        layers.LSTM(hidden, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(hidden),
        layers.Dropout(0.3),
        layers.Dense(vocab_size, activation="softmax"),
        ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train V4 two-hand ASL word LSTM (24-class vocab)"
    )
    parser.add_argument("--data-dir", type=Path,
                        default=Path("ml_pipeline/datasets/processed/msasl100_v6_24"),
                        help="Base dir holding <split>/<gloss>/<id>.npy (V6 MS-ASL, 261-dim)")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="Validation split dir; defaults to <data-dir>/val")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path,
                        default=Path("ml_pipeline/models/v6_24/word_model.keras"))
    args = parser.parse_args()

    vocab_24 = set(VOCAB_24)

    train_dir = args.data_dir / "train"
    val_dir = args.val_dir if args.val_dir is not None else args.data_dir / "val"

    if not train_dir.is_dir():
        print(f"No training data found under {train_dir}.")
        print("Extract V4 landmarks first:")
        print("  python -m ml_pipeline.preprocessing.prepare_dataset extract --split train --feature-version v4")
        return

    sequences, labels = load_dataset_v4(train_dir, allowed_labels=vocab_24)
    if not sequences:
        print(f"No training data found under {train_dir} for the 24-class vocab.")
        return

    unique_labels = sorted(set(labels))
    if len(unique_labels) != 24:
        print(f"Expected 24 classes, but found {len(unique_labels)}: {unique_labels}")
        return
    label2idx = {l: i for i, l in enumerate(unique_labels)}
    X = np.stack(sequences)
    y = np.array([label2idx[l] for l in labels])

    # Compute class weights (balanced inverse frequency)
    total_samples = len(y)
    num_classes = len(unique_labels)
    class_counts = np.bincount(y)
    smooth = 1.0
    class_weights = total_samples / (num_classes * (class_counts + smooth))
    class_weight_dict = {i: float(class_weights[i]) for i in range(num_classes)}

    # Augment training data with jitter only; V3 mirroring is not V4-safe.
    rng = np.random.default_rng(seed=42)
    n = X.shape[0]
    jitter = X + rng.normal(0.0, 0.02, X.shape).astype(np.float32)
    X_aug = np.concatenate([X, jitter], axis=0)
    y_aug = np.tile(y, 2)

    # Validation: official MS-ASL val split, mapped to train label indices
    val_sequences, val_labels = load_dataset_v4(val_dir, allowed_labels=vocab_24)
    validation_data = None
    if val_sequences:
        known = [l in label2idx for l in val_labels]
        skipped = len(known) - sum(known)
        if skipped:
            print(f"Warning: {skipped} validation samples had labels not seen during training.")
        X_val = np.stack([s for s, k in zip(val_sequences, known) if k])
        y_val = np.array([label2idx[l] for l, k in zip(val_labels, known) if k])
        validation_data = (X_val, y_val)
    else:
        print(f"No validation data found under {val_dir}.")

    model = build_model(len(unique_labels), timesteps=X.shape[1])
    model.summary()

    monitor = "val_accuracy" if validation_data else "loss"
    mode = "max" if validation_data else "min"
    ckpt = callbacks.ModelCheckpoint(
        str(args.out), save_best_only=True, monitor=monitor,
        save_weights_only=False, mode=mode)
    es = callbacks.EarlyStopping(monitor=monitor, patience=5, mode=mode,
                                 restore_best_weights=True)
    lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor='val_loss' if validation_data else 'loss',
        factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    callbacks_list = [ckpt, es, lr_scheduler]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.fit(
        X_aug, y_aug,
        validation_data=validation_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
    )

    with open(args.out.with_name("word_labels.json"), "w") as f:
        json.dump(unique_labels, f, indent=2)
    print(f"Model saved to {args.out}")
    print(f"Labels saved to {args.out.with_name('word_labels.json')}")


if __name__ == "__main__":
    main()
