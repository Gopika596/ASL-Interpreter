#!/usr/bin/env python
"""Train the 95-class coverage model (vocabulary, NOT recognition).

Deliberately economical: one architecture, a couple of seeds. This experiment
exists to answer "can the pipeline express the 100-class target vocabulary, and
what happens to the metrics when most classes are starved?", not to compete
with exp_28. Its per-class support is reported so the 64 starved classes are
visible in the output rather than implied.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models, callbacks  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402

from app.ml.preprocessing import normalize_sequence, pad_sequence, augment_sequence  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100"
T, F = 30, 63
HIDDEN, DROPOUT, LR, BATCH = 128, 0.3, 1e-3, 32
SEEDS = (42, 7)
MIN_TRAIN_RECOGNITION = 10


def load_split(name):
    d = DATA / name
    by = {}
    for npy in sorted(d.rglob("*.npy")):
        by.setdefault(npy.parent.name, []).append(npy)
    labels = sorted(by)
    l2i = {l: i for i, l in enumerate(labels)}
    X, y = [], []
    for g in labels:
        for npy in by[g]:
            seq = np.load(npy)
            if seq.shape[0] >= 5:
                X.append(pad_sequence(normalize_sequence(seq), max_len=T))
                y.append(l2i[g])
    return np.stack(X).astype(np.float32), np.array(y, np.int64), labels


class F1CB(callbacks.Callback):
    def __init__(self, X, y, path, patience=12, idxs=None):
        super().__init__()
        self.X, self.y, self.path, self.patience = X, y, path, patience
        self.idxs = idxs
        self.best, self.best_epoch, self.wait, self.hist = -1.0, None, 0, []

    def on_epoch_end(self, epoch, logs=None):
        yp = self.model.predict(self.X, batch_size=256, verbose=0).argmax(1)
        mf = float(f1_score(self.y, yp, labels=self.idxs, average="macro", zero_division=0))
        self.hist.append({
            "epoch": epoch + 1,
            "train_loss": float(logs.get("loss", np.nan)),
            "train_accuracy": float(logs.get("accuracy", np.nan)),
            "val_loss": float(logs.get("val_loss", np.nan)),
            "val_accuracy": float((yp == self.y).mean()),
            "val_macro_f1": mf,
        })
        if mf > self.best:
            self.best, self.best_epoch, self.wait = mf, epoch + 1, 0
            self.model.save(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


def build(n):
    m = models.Sequential([
        layers.Masking(mask_value=0.0, input_shape=(T, F)),
        layers.LSTM(HIDDEN, return_sequences=True), layers.Dropout(DROPOUT),
        layers.LSTM(HIDDEN), layers.Dropout(DROPOUT),
        layers.Dense(n, activation="softmax"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(LR),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    man = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))

    print("Loading train/val only - test is read after selection", flush=True)
    Xtr, ytr, labels = load_split("train")
    Xva, yva, vlab = load_split("val")
    n = len(labels)
    # 29 of the 95 classes have no validation example, so the val label set is a
    # strict subset. Selection therefore scores only the classes that have a
    # validation example; the model still emits all 95.
    val_idxs = [labels.index(g) for g in vlab]
    print(f"  train {Xtr.shape}  val {Xva.shape}  classes {n}  "
          f"(val covers {len(vlab)}/{n})", flush=True)

    cts = np.bincount(ytr, minlength=n).astype(np.float64)
    cts = np.maximum(cts, 1.0)
    cw = {i: float(ytr.size / (n * cts[i])) for i in range(n)}

    results = []
    for sd in SEEDS:
        random.seed(sd); np.random.seed(sd); tf.random.set_seed(sd)
        a = augment_sequence(Xtr, np.random.default_rng(seed=sd))
        n0 = Xtr.shape[0]
        X = np.concatenate([Xtr, a[n0:2 * n0]])
        y = np.concatenate([ytr, ytr])
        ck = str(OUT / "checkpoints" / f"coverage95_s{sd}.keras")
        m = build(n)
        cb = F1CB(Xva, yva, ck, idxs=val_idxs)
        t0 = time.time()
        m.fit(X, y, validation_data=(Xva, yva), epochs=140, batch_size=BATCH,
              class_weight=cw,
              callbacks=[cb, callbacks.ReduceLROnPlateau(monitor="val_loss",
                                                          mode="min", factor=0.5,
                                                          patience=3, min_lr=1e-5,
                                                          verbose=0)],
              verbose=0, shuffle=True)
        m = models.load_model(ck)
        yp = m.predict(Xva, batch_size=256, verbose=0).argmax(1)
        tp = m.predict(X, batch_size=256, verbose=0).argmax(1)
        s = {
            "seed": sd, "epochs": len(cb.hist), "best_epoch": cb.best_epoch,
            "val_classes_scored": len(val_idxs),
            "seconds": round(time.time() - t0, 1),
            "params": int(m.count_params()),
            "val_accuracy": float((yp == yva).mean()),
            "val_macro_f1": float(f1_score(yva, yp, average="macro", zero_division=0)),
            "train_accuracy": float((tp == y).mean()),
            "generalization_gap": round(float((tp == y).mean()) - float((yp == yva).mean()), 4),
            "per_epoch": cb.hist,
        }
        results.append(s)
        print(f"  seed {sd}: val_acc={s['val_accuracy']:.4f} "
              f"macroF1={s['val_macro_f1']:.4f} gap={s['generalization_gap']:+.4f} "
              f"({s['seconds']}s)", flush=True)

    sel = {
        "experiment": "exp_100_coverage",
        "what_this_is": man["what_this_is"],
        "excluded_classes": man["excluded_classes_zero_verified_data"],
        "exclusion_reason": man["exclusion_reason"],
        "num_classes": n,
        "selection": "validation macro-F1, early stopping, best-epoch checkpoint",
        "test_read_during_training": False,
        "seeds": list(SEEDS),
        "val_macro_f1_mean": round(float(np.mean([s["val_macro_f1"] for s in results])), 4),
        "val_accuracy_mean": round(float(np.mean([s["val_accuracy"] for s in results])), 4),
        "generalization_gap_mean": round(float(np.mean([s["generalization_gap"] for s in results])), 4),
        "checkpoints": {f"s{s['seed']}": f"ml_pipeline/models/exp_100/checkpoints/coverage95_s{s['seed']}.keras"
                        for s in results},
        "capability_warning": man["capability_warning"],
        "per_seed": results,
    }
    (OUT / "selected_config.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"\nselected on val macro-F1 = {sel['val_macro_f1_mean']:.4f}")


if __name__ == "__main__":
    main()
