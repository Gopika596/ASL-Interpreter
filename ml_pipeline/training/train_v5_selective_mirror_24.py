#!/usr/bin/env python
"""Train the word-level LSTM landmark-sequence model for a reduced 24-class vocabulary
with class-selective mirror augmentation.

Usage:
    python -m ml_pipeline.training.train_v5_selective_mirror_24 --epochs 50 --batch-size 32

Reads the official MS-ASL splits from `--data-dir`:

    <data-dir>/train/<gloss>/<id>.npy   (training split)
    <data-dir>/val/<gloss>/<id>.npy     (validation split, used as-is)

Each `.npy` is a raw `(30, 21, 3)` MediaPipe landmark sequence; it is
normalized exactly once with normalize_sequence (no random
`validation_split` is applied).

Mirror augmentation is applied selectively:
- All classes EXCEPT FINE and MAN receive mirror augmentation (3x).
- FINE and MAN receive only jitter augmentation (2x).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from app.ml.preprocessing import normalize_sequence, pad_sequence, augment_sequence


def load_dataset(data_dir: Path, allowed_labels=None):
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
            if seq.shape[0] < 5:
                continue
            seq = pad_sequence(normalize_sequence(seq), max_len=30)
            sequences.append(seq)
            labels.append(word)
    return sequences, labels


def build_model(vocab_size: int, timesteps: int = 30,
                feature_dim: int = 63, hidden: int = 128):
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
        description="Train ASL word LSTM with class-selective mirror augmentation"
    )
    parser.add_argument("--data-dir", type=Path,
                        default=Path("ml_pipeline/datasets/processed/msasl100"),
                        help="Base dir holding <split>/<gloss>/<id>.npy (MS-ASL)")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="Validation split dir; defaults to <data-dir>/val")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path,
                        default=Path("ml_pipeline/models/v5_selective_mirror_24/word_model.keras"))
    args = parser.parse_args()

    # Define the 24-class vocabulary
    vocab_24 = {
        "FINISH", "FRIEND", "FAMILY", "LEARN", "DOCTOR", "NO", "BUT", "NAME",
        "GOOD", "GIRL", "DRAW", "BOY", "FORGET", "BEAUTIFUL", "BATHROOM", "FINE",
        "DANCE", "LOST", "BAD", "HELLO", "BIG", "NIGHT", "COMPUTER", "MAN"
    }

    # Classes that DO NOT receive mirror augmentation
    NO_MIRROR = {"FINE", "MAN"}

    train_dir = args.data_dir / "train"
    val_dir = args.val_dir if args.val_dir is not None else args.data_dir / "val"

    # Training data: official MS-ASL train split only, filtered to 24 classes.
    sequences, labels = load_dataset(train_dir, allowed_labels=vocab_24)
    if not sequences:
        print(f"No training data found under {train_dir} for the 24-class vocab.")
        print("Extract landmarks first:  python -m "
              "ml_pipeline.preprocessing.prepare_dataset extract --split train")
        return

    # Encode labels from the training split only (deterministic ordering).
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
    class_weights = total_samples / (num_classes * class_counts)
    class_weight_dict = {i: class_weights[i] for i in range(num_classes)}

    # Class-selective augmentation:
    # - Classes NOT in NO_MIRROR: original + jitter + mirror+jitter (3x)
    # - Classes IN NO_MIRROR: original + jitter (2x)
    rng = np.random.default_rng(seed=42)

    X_aug_parts = []
    y_aug_parts = []

    for i, word in enumerate(unique_labels):
        mask = (y == i)
        X_class = X[mask]
        y_class = y[mask]
        n_class = len(X_class)

        if word in NO_MIRROR:
            # No mirror: original + jitter only (2x)
            jitter = X_class + rng.normal(0.0, 0.02, X_class.shape).astype(np.float32)
            X_aug_parts.append(X_class)
            X_aug_parts.append(jitter)
            y_aug_parts.append(y_class)
            y_aug_parts.append(y_class)
        else:
            # Mirror augmentation: original + jitter + mirror+jitter (3x)
            augmented = augment_sequence(X_class, rng)
            X_aug_parts.append(augmented)
            y_aug_parts.append(np.tile(y_class, 3))

    X_aug = np.vstack(X_aug_parts)
    y_aug = np.concatenate(y_aug_parts)

    # Verify counts
    print(f"Training samples: {len(X)} original")
    print(f"Augmented samples: {len(X_aug)}")
    for word in unique_labels:
        mask = (y == label2idx[word])
        n_orig = mask.sum()
        if word in NO_MIRROR:
            n_aug = n_orig * 2
        else:
            n_aug = n_orig * 3
        print(f"  {word}: {n_orig} -> {n_aug} {'(no mirror)' if word in NO_MIRROR else '(mirror)'}")

    # Validation data: official MS-ASL val split, filtered to 24 classes.
    val_sequences, val_labels = load_dataset(val_dir, allowed_labels=vocab_24)
    validation_data = None
    if val_sequences:
        known = [l in label2idx for l in val_labels]
        skipped = len(known) - sum(known)
        if skipped:
            print(f"Warning: {skipped} validation samples had labels not seen "
                  "during training; they were skipped.")
        X_val = np.stack([s for s, k in zip(val_sequences, known) if k])
        y_val = np.array([label2idx[l] for l, k in zip(val_labels, known) if k])
        validation_data = (X_val, y_val)
    else:
        print(f"No validation data found under {val_dir}; "
              "training without a validation set.")

    model = build_model(len(unique_labels), timesteps=X.shape[1])
    model.summary()

    # Compute monitor and mode for callbacks
    monitor = "val_accuracy" if validation_data else "loss"
    mode = "max" if validation_data else "min"
    ckpt = callbacks.ModelCheckpoint(
        str(args.out), save_best_only=True, monitor=monitor,
        save_weights_only=False, mode=mode)
    es = callbacks.EarlyStopping(monitor=monitor, patience=5,
                                 mode=mode, restore_best_weights=True)
    lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor='val_loss' if validation_data else 'loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1)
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

    # Save labels mapping alongside the model
    with open(args.out.with_name("word_labels.json"), "w") as f:
        json.dump(unique_labels, f, indent=2)
    print(f"Model saved to {args.out}")
    print(f"Labels saved to {args.out.with_name('word_labels.json')}")


if __name__ == "__main__":
    main()
