#!/usr/bin/env python
"""Day 4 Task 2: regularization sweep on the isolated exp_24 dataset.

Design constraints honoured here:
  * The test split is NEVER read during the sweep. Model selection uses the
    official MS-ASL validation split only. `evaluate_exp24.py` touches test
    once, after the winner is fixed and written to selected_config.json.
  * Every config trains from the same seed and the same cached feature tensors,
    so config-to-config differences are attributable to regularization only.
  * No new augmentation is introduced. The only optional transform is the
    project's existing, already-shipped `augment_sequence` jitter (sigma 0.02),
    which is toggled per config so its effect is measured rather than assumed.
  * Nothing outside ml_pipeline/models/exp_24/ is written.

Usage:
    python -m ml_pipeline.training.day4.train_exp24
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models, callbacks  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from app.ml.preprocessing import normalize_sequence, pad_sequence, augment_sequence  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_24"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"
TIMESTEPS = 30
FEATURE_DIM = 63
SEED = 42


# --------------------------------------------------------------------------- #
# Configs                                                                      #
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    name: str
    hidden: int = 128
    layers_n: int = 2
    dropout: float = 0.3
    l2_kernel: float = 0.0
    l2_recurrent: float = 0.0
    dense_units: int = 0
    dropout_dense: float = 0.0
    class_weighting: str = "balanced"     # balanced | sqrt_balanced | none
    jitter: bool = False                  # existing project augmentation
    mirror: bool = False                  # existing project augmentation
    clipnorm: float = 0.0
    lr: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 140
    patience: int = 12
    label_smoothing: float = 0.0
    rationale: str = ""


CONFIGS = [
    Config(
        name="c1_reference_noaug",
        dropout=0.3, class_weighting="balanced", jitter=False, mirror=False,
        rationale="Day 3 architecture with the project augmentation removed, so the "
                  "sweep has a clean unregularised-by-augmentation reference.",
    ),
    Config(
        name="c2_reference_jitter",
        dropout=0.3, class_weighting="balanced", jitter=True, mirror=False,
        rationale="Exact exp_16 recipe (jitter 2x) transplanted to 24 classes; the "
                  "comparability anchor for Day 3.",
    ),
    Config(
        name="c3_jitter_mirror",
        dropout=0.3, class_weighting="balanced", jitter=True, mirror=True,
        rationale="Full 3x expansion of the project's existing augment_sequence.",
    ),
    Config(
        name="c4_drop50_l2_1e-3",
        dropout=0.5, l2_kernel=1e-3, l2_recurrent=1e-3, class_weighting="balanced",
        jitter=True,
        rationale="Higher dropout plus explicit L2 on kernel and recurrent weights.",
    ),
    Config(
        name="c5_small64_drop50_l2_1e-3",
        hidden=64, dropout=0.5, l2_kernel=1e-3, l2_recurrent=1e-3,
        class_weighting="balanced", jitter=True,
        rationale="Halve capacity: with 533 training samples over 24 classes the "
                  "2x128 LSTM is over-parameterised by roughly an order of magnitude.",
    ),
    Config(
        name="c6_sqrt_weights_drop40",
        dropout=0.4, l2_kernel=1e-4, l2_recurrent=1e-4,
        class_weighting="sqrt_balanced", jitter=True,
        rationale="Soften the inverse-frequency weights (sqrt) so the 11-sample "
                  "classes stop dominating the gradient.",
    ),
    Config(
        name="c7_no_class_weights_drop50",
        dropout=0.5, l2_kernel=1e-3, l2_recurrent=1e-3,
        class_weighting="none", jitter=True,
        rationale="Ablate class weighting entirely to measure its contribution.",
    ),
    Config(
        name="c8_small64_dense_drop50",
        hidden=64, dense_units=64, dropout=0.5, dropout_dense=0.3,
        l2_kernel=1e-3, l2_recurrent=1e-3, class_weighting="balanced", jitter=True,
        clipnorm=1.0,
        rationale="Bottleneck head plus gradient clipping.",
    ),
]


# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #
def load_split(split_dir: Path):
    """Return (X, y_index, y_label, filenames). Normalisation happens here."""
    X, y, names = [], [], []
    labels = []
    for class_dir in sorted(split_dir.iterdir()):
        if class_dir.is_dir():
            labels.append(class_dir.name)
    label2idx = {l: i for i, l in enumerate(labels)}
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        idx = label2idx[class_dir.name]
        for npy in sorted(class_dir.glob("*.npy")):
            seq = np.load(npy)
            if seq.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(seq), max_len=TIMESTEPS))
            y.append(idx)
            names.append(f"{split_dir.name}/{class_dir.name}/{npy.name}")
    return (np.stack(X).astype(np.float32), np.array(y, dtype=np.int64),
            labels, names)


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class MacroF1Callback(callbacks.Callback):
    """Val macro-F1 per epoch; drives checkpointing, patience and the curve log.

    Keras only logs metrics declared in `compile`, so early stopping on macro-F1
    is implemented here rather than delegated to `EarlyStopping`.
    """

    def __init__(self, X_val, y_val, ckpt_path, patience):
        super().__init__()
        self.X_val, self.y_val = X_val, y_val
        self.ckpt_path = ckpt_path
        self.patience = patience
        self.best = -1.0
        self.best_epoch = None
        self.wait = 0
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        preds = self.model.predict(self.X_val, batch_size=256, verbose=0)
        yp = preds.argmax(axis=1)
        macro = f1_score(self.y_val, yp, average="macro", zero_division=0)
        weighted = f1_score(self.y_val, yp, average="weighted", zero_division=0)
        acc = float((yp == self.y_val).mean())
        self.history.append({
            "epoch": epoch + 1,
            "val_macro_f1": float(macro),
            "val_weighted_f1": float(weighted),
            "val_accuracy_sklearn": acc,
            "val_loss": float(logs.get("val_loss", float("nan"))),
            "train_loss": float(logs.get("loss", float("nan"))),
            "train_accuracy": float(logs.get("accuracy", float("nan"))),
            "lr": float(self.model.optimizer.learning_rate.numpy()),
        })
        if macro > self.best:
            self.best = macro
            self.best_epoch = epoch + 1
            self.wait = 0
            self.model.save(self.ckpt_path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


# --------------------------------------------------------------------------- #
# Model                                                                        #
# --------------------------------------------------------------------------- #
def build_model(cfg: Config, n_classes: int):
    reg_k = tf.keras.regularizers.l2(cfg.l2_kernel) if cfg.l2_kernel > 0 else None
    reg_r = tf.keras.regularizers.l2(cfg.l2_recurrent) if cfg.l2_recurrent > 0 else None
    units = cfg.hidden
    blocks = [layers.Masking(mask_value=0.0, input_shape=(TIMESTEPS, FEATURE_DIM))]
    for i in range(cfg.layers_n):
        last = i == cfg.layers_n - 1
        blocks.append(layers.LSTM(
            units, return_sequences=not last,
            kernel_regularizer=reg_k, recurrent_regularizer=reg_r,
        ))
        blocks.append(layers.Dropout(cfg.dropout))
    if cfg.dense_units:
        blocks.append(layers.Dense(cfg.dense_units, activation="relu",
                                   kernel_regularizer=reg_k))
        blocks.append(layers.Dropout(cfg.dropout_dense))
    blocks.append(layers.Dense(n_classes, activation="softmax",
                               kernel_regularizer=reg_k))

    model = models.Sequential(blocks)
    opt = tf.keras.optimizers.Adam(learning_rate=cfg.lr)
    if cfg.clipnorm > 0:
        opt.clipnorm = cfg.clipnorm
    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weights(cfg: Config, y: np.ndarray, n_classes: int):
    if cfg.class_weighting == "none":
        return None
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = y.size / (n_classes * counts)
    if cfg.class_weighting == "sqrt_balanced":
        w = np.sqrt(w)
    return {i: float(w[i]) for i in range(n_classes)}


def train_one(cfg: Config, X_tr, y_tr, X_val, y_val, n_classes, ckpt_dir: Path,
              verbose=0):
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)

    # augment_sequence returns [original, jittered, mirrored+jittered]; take the
    # blocks this config asks for. No new transform is defined here.
    n = X_tr.shape[0]
    blocks, label_blocks = [X_tr], [y_tr]
    if cfg.jitter or cfg.mirror:
        aug = augment_sequence(X_tr, np.random.default_rng(seed=SEED))
        if cfg.jitter:
            blocks.append(aug[n:2 * n])
            label_blocks.append(y_tr)
        if cfg.mirror:
            blocks.append(aug[2 * n:3 * n])
            label_blocks.append(y_tr)
    X_fit = np.concatenate(blocks, axis=0)
    y_fit = np.concatenate(label_blocks, axis=0)

    ckpt = str(ckpt_dir / f"{cfg.name}.keras")
    model = build_model(cfg, n_classes)
    f1_cb = MacroF1Callback(X_val, y_val, ckpt, cfg.patience)
    cbs = [
        f1_cb,
        callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                                     patience=3, min_lr=1e-5, verbose=0),
    ]
    t0 = time.time()
    model.fit(
        X_fit, y_fit,
        validation_data=(X_val, y_val),
        epochs=cfg.max_epochs, batch_size=cfg.batch_size,
        callbacks=cbs, class_weight=class_weights(cfg, y_tr, n_classes),
        verbose=verbose, shuffle=True,
    )
    elapsed = time.time() - t0

    # The callback already saved the best-macro-F1 weights; reload them so the
    # returned model, the checkpoint and the reported numbers are the same state.
    model = models.load_model(ckpt)

    per_epoch = f1_cb.history
    preds = model.predict(X_val, batch_size=256, verbose=0).argmax(axis=1)
    train_pred = model.predict(X_fit, batch_size=256, verbose=0).argmax(axis=1)
    train_acc = float((train_pred == y_fit).mean())

    summary = {
        "config": asdict(cfg),
        "params": int(model.count_params()),
        "seconds": round(elapsed, 1),
        "fit_samples": int(X_fit.shape[0]),
        "epochs_run": len(per_epoch),
        "best_epoch": f1_cb.best_epoch,
        "val_macro_f1": float(f1_score(y_val, preds, average="macro", zero_division=0)),
        "val_weighted_f1": float(f1_score(y_val, preds, average="weighted", zero_division=0)),
        "val_accuracy": float((preds == y_val).mean()),
        "train_accuracy_on_fit_set": train_acc,
        "generalization_gap": round(train_acc - float((preds == y_val).mean()), 4),
        "per_epoch": per_epoch,
    }
    return model, summary


def main():
    ap = argparse.ArgumentParser(description="Day 4 regularization sweep (validation only)")
    ap.add_argument("--configs", nargs="*", default=None,
                    help="subset of config names to run")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--verbose", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    configs = [c for c in CONFIGS if args.configs is None or c.name in args.configs]
    if args.epochs:
        for c in configs:
            c.max_epochs = args.epochs

    print("Loading exp_24 (train/val only - test is not touched)...", flush=True)
    X_tr, y_tr, labels, tr_names = load_split(DATA_DIR / "train")
    X_val, y_val, val_labels, val_names = load_split(DATA_DIR / "val")
    assert labels == val_labels, f"label order mismatch: {labels} vs {val_labels}"
    n_classes = len(labels)
    print(f"  train {X_tr.shape}  val {X_val.shape}  classes {n_classes}", flush=True)

    dataset_fingerprint = {
        "train_sha256_16": sha256_array(X_tr),
        "val_sha256_16": sha256_array(X_val),
        "y_train_sha256_16": sha256_array(y_tr),
        "y_val_sha256_16": sha256_array(y_val),
        "labels": labels,
    }
    (OUT_DIR / "dataset_fingerprint.json").write_text(
        json.dumps(dataset_fingerprint, indent=2), encoding="utf-8")

    results = []
    for cfg in configs:
        print(f"\n=== {cfg.name} ===", flush=True)
        model, summary = train_one(cfg, X_tr, y_tr, X_val, y_val, n_classes,
                                   ckpt_dir, verbose=args.verbose)
        results.append(summary)
        print(f"  params={summary['params']}  epochs={summary['epochs_run']}  "
              f"best_epoch={summary['best_epoch']}", flush=True)
        print(f"  VAL  acc={summary['val_accuracy']:.4f}  "
              f"macroF1={summary['val_macro_f1']:.4f}  "
              f"wF1={summary['val_weighted_f1']:.4f}", flush=True)
        print(f"  TRAIN acc={summary['train_accuracy_on_fit_set']:.4f}  "
              f"gap={summary['generalization_gap']:+.4f}  "
              f"({summary['seconds']}s)", flush=True)
        (OUT_DIR / "sweep_results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")

    # ---- Selection: validation macro-F1, tie-broken by lower val loss ------
    def loss_of(summary):
        eps = summary["per_epoch"]
        best = max(eps, key=lambda e: e["val_macro_f1"])
        return best["val_loss"]

    ranked = sorted(results,
                    key=lambda s: (-s["val_macro_f1"], loss_of(s)))
    winner = ranked[0]

    selected = {
        "selected_config": winner["config"],
        "selection_metric": "validation macro-F1 (tie-break: lowest val_loss at that epoch)",
        "selected_on": "official MS-ASL val split only; test set never read",
        "validation_metrics": {
            "accuracy": winner["val_accuracy"],
            "macro_f1": winner["val_macro_f1"],
            "weighted_f1": winner["val_weighted_f1"],
            "train_accuracy_on_fit_set": winner["train_accuracy_on_fit_set"],
            "generalization_gap": winner["generalization_gap"],
        },
        "checkpoint": str((ckpt_dir / f"{winner['config']['name']}.keras")),
        "ranking": [
            {"name": s["config"]["name"],
             "val_accuracy": s["val_accuracy"],
             "val_macro_f1": s["val_macro_f1"],
             "val_weighted_f1": s["val_weighted_f1"],
             "generalization_gap": s["generalization_gap"],
             "params": s["params"]}
            for s in ranked
        ],
    }
    (OUT_DIR / "selected_config.json").write_text(
        json.dumps(selected, indent=2), encoding="utf-8")

    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "dataset_fingerprint": dataset_fingerprint,
        "experiment": "exp_24",
        "source_dataset": str(DATA_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "train_samples": int(X_tr.shape[0]),
        "val_samples": int(X_val.shape[0]),
        "test_samples_read": False,
        "selection": "validation-only; test evaluated once by evaluate_exp24.py",
        "normalisation": "app.ml.preprocessing.normalize_sequence + pad_sequence(30)",
        "augmentation_source": "app.ml.preprocessing.augment_sequence (pre-existing)",
    }
    (OUT_DIR / "reproducibility.json").write_text(
        json.dumps(env, indent=2), encoding="utf-8")

    print(f"\n=== SELECTED: {winner['config']['name']} ===")
    print(f"  val acc={winner['val_accuracy']:.4f}  "
          f"macroF1={winner['val_macro_f1']:.4f}  wF1={winner['val_weighted_f1']:.4f}")
    print(f"\nRanking:")
    for i, s in enumerate(ranked, 1):
        print(f"  {i}. {s['config']['name']:<32} macroF1={s['val_macro_f1']:.4f} "
              f"acc={s['val_accuracy']:.4f} gap={s['generalization_gap']:+.4f} "
              f"params={s['params']}")
    print(f"\nselected_config.json written to {OUT_DIR}")


if __name__ == "__main__":
    main()
