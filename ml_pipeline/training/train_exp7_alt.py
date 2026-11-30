#!/usr/bin/env python
"""Train the word-level LSTM model on pre-normalized features (V3 or V4) for 100 classes.

Usage:
    python -m ml_pipeline.training.train_exp7_alt --feature-version v3 --seed 42

Reads features from `--data-dir`:
    <data-dir>/train/<gloss>/<id>.npy   (training split)
    <data-dir>/val/<gloss>/<id>.npy     (validation split)

For V3, each .npy is a raw (30, 21, 3) landmark sequence; it is normalized exactly once to (30, 63) via normalize_sequence.
For V4, each .npy is a pre-normalized (30, 252) float32 array containing
[left_norm(63), right_norm(63), left_delta(63), right_delta(63)].

The model architecture is the same: Masking -> LSTM(128) -> Dropout(0.3) -> LSTM(128) -> Dropout(0.3) -> Dense(100) softmax.

No augmentation (jitter off, mirror off).
Checkpoint selection based on validation macro-F1.
Early stopping and LR schedule based on val_loss.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

from app.utils.constants import FEATURE_DIM, FEATURE_DIM_V4
from app.ml.preprocessing import normalize_sequence, pad_sequence


def load_dataset(data_dir: Path, feature_version: str, allowed_labels=None):
    """Walk *data_dir* and return (sequences, labels).

    For V3, each .npy has shape (30, 21, 3) and will be normalized to (30, 63).
    For V4, each .npy has shape (30, 252) and dtype float32.
    """
    sequences, labels = [], []
    for word_dir in sorted(data_dir.iterdir()):
        if not word_dir.is_dir():
            continue
        word = word_dir.name.lower()  # Convert to lowercase to match manifest
        if allowed_labels is not None and word not in allowed_labels:
            continue
        for npy_file in sorted(word_dir.glob("*.npy")):
            if feature_version == "v3":
                # Load raw landmark sequence
                seq = np.load(npy_file)
                if seq.shape != (30, 21, 3):
                    raise ValueError(
                        f"V3 sequence {npy_file} has shape {seq.shape}; "
                        f"expected (30, 21, 3)"
                    )
                if seq.shape[0] < 5:
                    continue
                # Normalize each frame to wrist origin and palm scale
                normalized_seq = normalize_sequence(seq)
                # Pad/trim to exactly 30 frames
                normalized_seq = pad_sequence(normalized_seq, max_len=30)
                sequences.append(normalized_seq)
            else:  # v4
                seq = np.load(npy_file)
                if seq.shape != (30, 252):
                    raise ValueError(
                        f"V4 sequence {npy_file} has shape {seq.shape}; "
                        f"expected (30, 252)"
                    )
                if seq.shape[0] < 5:
                    continue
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


class MacroF1Checkpoint(callbacks.Callback):
    """Callback to save the model after each epoch if validation macro-F1 improves."""
    def __init__(self, filepath, monitor='val_macro_f1', mode='max', verbose=0):
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.verbose = verbose
        self.best = -np.inf if mode == 'max' else np.inf
        self.val_data = None

    def set_validation_data(self, val_data, label2idx):
        self.val_data = val_data
        self.label2idx = label2idx

    def on_epoch_end(self, epoch, logs=None):
        if self.val_data is None:
            return
        X_val, y_val = self.val_data
        # Predict
        y_pred = self.model.predict(X_val, verbose=0)
        y_pred_labels = np.argmax(y_pred, axis=1)
        # Compute macro F1
        from sklearn.metrics import f1_score
        macro_f1 = f1_score(y_val, y_pred_labels, average='macro')
        current = macro_f1
        if self.mode == 'max' and current > self.best:
            if self.verbose > 0:
                print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.5f} to {current:.5f}, saving model to {self.filepath}")
            self.best = current
            self.model.save(self.filepath, overwrite=True)
        elif self.mode == 'min' and current < self.best:
            if self.verbose > 0:
                print(f"\nEpoch {epoch+1}: {self.monitor} improved from {self.best:.5f} to {current:.5f}, saving model to {self.filepath}")
            self.best = current
            self.model.save(self.filepath, overwrite=True)
        else:
            if self.verbose > 0:
                print(f"\nEpoch {epoch+1}: {self.monitor} did not improve from {self.best:.5f}")


def main():
    parser = argparse.ArgumentParser(
        description="Train ASL word LSTM on pre-normalized features (V3 or V4) for 100 classes"
    )
    parser.add_argument("--feature-version", choices=["v3", "v4"], required=True,
                        help="Feature version: v3 for raw (30,21,3) -> normalized (30,63), v4 for pre-normalized (30,252)")
    parser.add_argument("--data-dir", type=Path,
                        help="Base dir holding <split>/<gloss>/<id>.npy features. "
                             "If not specified, defaults to msasl100 for v3 or msasl100_v4_24 for v4.")
    parser.add_argument("--val-dir", type=Path, default=None,
                        help="Validation split dir; defaults to <data-dir>/val")
    parser.add_argument("--epochs", type=int, default=140,
                        help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for training.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--out", type=Path,
                        help="Output directory for the model. "
                             "If not specified, defaults to ml_pipeline/models/exp7_<feature_version>/seed<seed>/")
    args = parser.parse_args()

    # Set default directories based on feature version
    if args.data_dir is None:
        if args.feature_version == "v3":
            args.data_dir = Path("ml_pipeline/datasets/processed/msasl100")
        else:  # v4
            args.data_dir = Path("ml_pipeline/datasets/processed/msasl100_v4_24")
    if args.val_dir is None:
        args.val_dir = args.data_dir / "val"

    # Set default output directory
    if args.out is None:
        args.out = Path(f"ml_pipeline/models/exp7_{args.feature_version}/seed{args.seed}")
    else:
        args.out = args.out.resolve()

    # Load manifest to get the label order (to ensure consistency with the baseline)
    manifest_path = Path("ml_pipeline/datasets/manifests/msasl100.json")
    manifest = json.loads(manifest_path.read_text())
    # The manifest's vocabulary is in order of label 0..99
    vocab_labels = [item["gloss"] for item in manifest["vocabulary"]]
    label2idx = {label: idx for idx, label in enumerate(vocab_labels)}
    vocab_size = len(vocab_labels)

    train_dir = args.data_dir / "train"
    val_dir = args.val_dir

    if not train_dir.is_dir():
        print(f"No training data found under {train_dir}.")
        print("Extract landmarks first:")
        if args.feature_version == "v3":
            print("  python -m ml_pipeline.preprocessing.prepare_dataset extract --split train --feature-version v3")
        else:
            print("  python -m ml_pipeline.preprocessing.prepare_dataset extract --split train --feature-version v4")
        return

    print(f"Loading training data from {train_dir}")
    sequences, labels = load_dataset(train_dir, args.feature_version, allowed_labels=None)
    if not sequences:
        print(f"No training data found under {train_dir}.")
        return

    # Map labels to indices using the manifest order
    try:
        y = np.array([label2idx[l] for l in labels])
    except KeyError as e:
        print(f"Error: Label {e} not found in manifest vocabulary.")
        return

    X = np.stack(sequences)
    print(f"Loaded {len(X)} training sequences with shape {X.shape}")

    # Compute class weights (balanced inverse frequency)
    total_samples = len(y)
    num_classes = vocab_size
    class_counts = np.bincount(y)
    # Avoid division by zero (should not happen because each class in manifest appears at least once? Not necessarily.)
    # We'll add a small smooth to avoid division by zero.
    smooth = 1.0
    class_weights = total_samples / (num_classes * (class_counts + smooth))
    class_weight_dict = {i: float(class_weights[i]) for i in range(num_classes)}

    # Load validation data
    print(f"Loading validation data from {val_dir}")
    val_sequences, val_labels = load_dataset(val_dir, args.feature_version, allowed_labels=None)
    validation_data = None
    if val_sequences:
        try:
            y_val = np.array([label2idx[l] for l in val_labels])
        except KeyError as e:
            print(f"Error: Label {e} in validation set not found in manifest vocabulary.")
            return
        X_val = np.stack(val_sequences)
        # Check that all validation labels are in the training label set (should be, but we'll skip unknowns)
        known = [l in label2idx for l in val_labels]
        skipped = len(known) - sum(known)
        if skipped:
            print(f"Warning: {skipped} validation samples had labels not seen in training; they were skipped.")
        X_val = np.stack([s for s, k in zip(val_sequences, known) if k])
        y_val = np.array([label2idx[l] for l, k in zip(val_labels, known) if k])
        validation_data = (X_val, y_val)
        print(f"Loaded {len(X_val)} validation sequences.")
    else:
        print(f"No validation data found under {val_dir}; training without validation set.")

    model = build_model(vocab_size, timesteps=X.shape[1],
                        feature_dim=FEATURE_DIM if args.feature_version == "v3" else FEATURE_DIM_V4,
                        hidden=128)
    model.summary()

    # Compute monitor and mode for callbacks
    # We will use two monitors: val_loss for LR scheduler and early stopping, and val_macro_f1 for checkpointing
    monitor_loss = "val_loss" if validation_data else "loss"
    mode_loss = "min" if validation_data else "min"
    monitor_f1 = "val_macro_f1"
    mode_f1 = "max"

    # Callbacks
    # Early stopping and LR scheduler based on val_loss
    es = callbacks.EarlyStopping(monitor=monitor_loss, patience=12,
                                 mode=mode_loss, restore_best_weights=True)
    lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor=monitor_loss,
        factor=0.5, patience=3, min_lr=1e-5, verbose=1)
    # Checkpoint based on macro F1
    checkpoint_path = args.out / "best_model.keras"
    checkpoint = MacroF1Checkpoint(filepath=str(checkpoint_path),
                                   monitor=monitor_f1, mode=mode_f1, verbose=1)
    # We need to set the validation data for the checkpoint callback
    if validation_data:
        checkpoint.set_validation_data(validation_data, label2idx)

    callbacks_list = [es, lr_scheduler, checkpoint]

    args.out.parent.mkdir(parents=0, exist_ok=True)
    history = model.fit(
        X, y,
        validation_data=validation_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks_list,
        class_weight=class_weight_dict,
    )

    # Save the final model (last epoch) as well
    final_model_path = args.out / "final_model.keras"
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

    # Save labels mapping alongside the model (in manifest order)
    with open(args.out / "word_labels.json", "w") as f:
        json.dump(vocab_labels, f, indent=2)
    print(f"Labels saved to {args.out / 'word_labels.json'}")
    
    # Also save training history
    history_path = args.out / "training_history.json"
    # Convert history to serializable dict
    hist_dict = {}
    for key, value in history.history.items():
        hist_dict[key] = [float(v) for v in value]
    with open(history_path, 'w') as f:
        json.dump(hist_dict, f, indent=2)
    print(f"Training history saved to {history_path}")


if __name__ == "__main__":
    main()