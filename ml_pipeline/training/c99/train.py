#!/usr/bin/env python
"""Train the 99-class model, selecting on validation only.

Selection discipline, and the scope limit that comes with it:
  * The checkpoint metric is macro-F1 computed ONLY over the classes that have
    a validation example (68 of 99). The remaining 31 have no validation data
    and cannot be selected on, are never scored during selection, and are
    reported as unmeasurable afterwards. Nothing is fabricated or borrowed to
    close that gap.
  * The test split is never loaded by this script.
  * Multi-seed: a config is judged on the mean validation macro-F1 across
    seeds, so a winner is not one lucky initialisation.

Two data variants are trained so the Day 7 domain-shift finding is re-tested
on this vocabulary rather than assumed: official-only train, and official plus
the confirmed auxiliary sequences.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import layers, models, callbacks  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from app.ml.preprocessing import normalize_sequence, pad_sequence, augment_sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_99"
OUT = ROOT / "ml_pipeline" / "models" / "exp_99"
T, F = 30, 63
SEEDS = (42, 7)


@dataclass
class Config:
    name: str
    use_aux: bool = False
    hidden: int = 128
    layers_n: int = 2
    dropout: float = 0.3
    l2_kernel: float = 0.0
    l2_recurrent: float = 0.0
    class_weighting: str = "balanced"
    jitter: bool = True
    mirror: bool = False
    lr: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 140
    patience: int = 12
    rationale: str = ""


CONFIGS = [
    Config("v1_official_jitter", use_aux=False,
           rationale="official MS-ASL train only, existing jitter augmentation. "
                     "Direct test of whether the 24-class recipe survives 99 classes"),
    Config("v2_official_noaug", use_aux=False, jitter=False,
           rationale="official only, no augmentation"),
    Config("v3_official_sqrtweights", use_aux=False,
           class_weighting="sqrt_balanced", dropout=0.4,
           l2_kernel=1e-4, l2_recurrent=1e-4,
           rationale="official only, softened class weights so 1-sample classes "
                     "stop dominating the gradient"),
    Config("v4_aux_jitter", use_aux=True,
           rationale="adds the confirmed auxiliary sequences, re-testing the Day 7 "
                     "domain-shift finding on this vocabulary"),
    Config("v5_aux_sqrtweights", use_aux=True, class_weighting="sqrt_balanced",
           dropout=0.4, l2_kernel=1e-4, l2_recurrent=1e-4,
           rationale="auxiliary with softened class weights"),
    Config("v6_official_small", use_aux=False, hidden=64, dropout=0.5,
           l2_kernel=1e-3, l2_recurrent=1e-3,
           rationale="quarter capacity; median class holds 3 training sequences"),
]


def load_split(name, data_dir, label_space=None):
    """Load a split, indexing into `label_space` when the split is incomplete.

    val/ holds only the 68 classes that have validation data, so its label set
    is a strict subset of the 99-class vocabulary. Indexing into the full
    space keeps the output layer and the validation targets aligned without
    inventing samples for the 31 missing classes.
    """
    d = Path(data_dir) / name
    by = {}
    for npy in sorted(d.rglob("*.npy")):
        by.setdefault(npy.parent.name, []).append(npy)
    space = list(label_space) if label_space else sorted(by)
    l2i = {l: i for i, l in enumerate(space)}
    X, y, present = [], [], []
    for g in space:
        if g not in by:
            continue
        for npy in by[g]:
            s = np.load(npy)
            if s.shape[0] >= 5:
                X.append(pad_sequence(normalize_sequence(s), max_len=T))
                y.append(l2i[g])
        present.append(g)
    return (np.stack(X).astype(np.float32), np.array(y, np.int64), space, present)


class ValF1(callbacks.Callback):
    def __init__(self, X, y, labels, path, val_idxs, patience):
        super().__init__()
        self.X, self.y, self.labels = X, y, labels
        self.path, self.idxs, self.patience = path, val_idxs, patience
        self.best, self.best_epoch, self.wait, self.hist = -1.0, None, 0, []

    def on_epoch_end(self, epoch, logs=None):
        yp = self.model.predict(self.X, batch_size=512, verbose=0).argmax(1)
        # macro-F1 restricted to classes that HAVE a validation example
        mf = float(f1_score(self.y, yp, labels=self.idxs, average="macro",
                            zero_division=0))
        acc = float((yp == self.y).mean())
        self.hist.append({
            "epoch": epoch + 1,
            "train_loss": float(logs.get("loss", np.nan)),
            "train_accuracy": float(logs.get("accuracy", np.nan)),
            "val_loss": float(logs.get("val_loss", np.nan)),
            "val_accuracy_all": acc,
            "val_macro_f1_measurable": mf,
        })
        if mf > self.best:
            self.best, self.best_epoch, self.wait = mf, epoch + 1, 0
            self.model.save(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


def build(cfg, n):
    rk = tf.keras.regularizers.l2(cfg.l2_kernel) if cfg.l2_kernel > 0 else None
    rr = tf.keras.regularizers.l2(cfg.l2_recurrent) if cfg.l2_recurrent > 0 else None
    blocks = [layers.Masking(mask_value=0.0, input_shape=(T, F))]
    for i in range(cfg.layers_n):
        blocks.append(layers.LSTM(cfg.hidden, return_sequences=i < cfg.layers_n - 1,
                                  kernel_regularizer=rk, recurrent_regularizer=rr))
        blocks.append(layers.Dropout(cfg.dropout))
    blocks.append(layers.Dense(n, activation="softmax", kernel_regularizer=rk))
    m = models.Sequential(blocks)
    m.compile(optimizer=tf.keras.optimizers.Adam(cfg.lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def weights(cfg, y, n):
    if cfg.class_weighting == "none":
        return None
    c = np.maximum(np.bincount(y, minlength=n).astype(np.float64), 1.0)
    w = y.size / (n * c)
    if cfg.class_weighting == "sqrt_balanced":
        w = np.sqrt(w)
    return {i: float(w[i]) for i in range(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    data = args.data.resolve()
    out = args.out.resolve()

    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    scope = man.get("selection_scope") or {
        "classes_with_val": [g for g in man["classes"]
                             if man["per_class_counts"]["val"].get(g, 0) >= 1],
        "classes_without_val": [g for g in man["classes"]
                                if man["per_class_counts"]["val"].get(g, 0) == 0],
        "classes_with_test": [g for g in man["classes"]
                              if man["per_class_counts"]["test"].get(g, 0) >= 1],
    }
    val_idxs = [man["classes"].index(g) for g in scope["classes_with_val"]]

    print("Loading train/val ONLY - test is never read here", flush=True)
    Xtr, ytr, labels, _ = load_split("train", data)
    # A dataset variant may declare more classes than it holds training files
    # for (the official-only variant omits the 6 classes that exist solely via
    # auxiliary data). The model is sized to what is actually trainable and the
    # shortfall is logged rather than papered over.
    declared = man["classes"]
    if labels != declared:
        missing = sorted(set(declared) - set(labels))
        print(f"  NOTE: {len(missing)} declared classes have no train files and are "
              f"dropped from this variant: {missing}", flush=True)
        man["classes"] = labels
        man["selection_scope"] = {k: [g for g in v if g in set(labels)] for k, v in
                                  man["selection_scope"].items()}
        man["measurement_scope"]["measurable_classes"] = [
            g for g in man["measurement_scope"]["measurable_classes"] if g in set(labels)]
    Xva, yva, _, val_present = load_split("val", data, label_space=labels)
    n = len(labels)
    assert sorted(val_present) == sorted(scope["classes_with_val"])
    print(f"  train {Xtr.shape}  val {Xva.shape}  classes {n}", flush=True)
    print(f"  selection scoped to {len(val_idxs)} classes that have val data", flush=True)

    cfgs = [c for c in CONFIGS if args.configs is None or c.name in args.configs]
    for c in cfgs:
        if args.max_epochs:
            c.max_epochs = args.max_epochs

    results = []
    for cfg in cfgs:
        per_seed = []
        for sd in args.seeds:
            random.seed(sd); np.random.seed(sd); tf.random.set_seed(sd)
            parts, ys = [Xtr], [ytr]
            if cfg.jitter or cfg.mirror:
                a = augment_sequence(Xtr, np.random.default_rng(seed=sd))
                n0 = Xtr.shape[0]
                if cfg.jitter:
                    parts.append(a[n0:2 * n0]); ys.append(ytr)
                if cfg.mirror:
                    parts.append(a[2 * n0:3 * n0]); ys.append(ytr)
            X = np.concatenate(parts); y = np.concatenate(ys)
            ck = str(out / "checkpoints" / f"{cfg.name}_s{sd}.keras")
            m = build(cfg, n)
            cb = ValF1(Xva, yva, labels, ck, val_idxs, cfg.patience)
            t0 = time.time()
            m.fit(X, y, validation_data=(Xva, yva), epochs=cfg.max_epochs,
                  batch_size=cfg.batch_size, class_weight=weights(cfg, ytr, n),
                  callbacks=[cb, callbacks.ReduceLROnPlateau(
                      monitor="val_loss", mode="min", factor=0.5, patience=3,
                      min_lr=1e-5, verbose=0)],
                  verbose=0, shuffle=True)
            m = models.load_model(ck)
            yp = m.predict(Xva, batch_size=512, verbose=0).argmax(1)
            tp = m.predict(X, batch_size=512, verbose=0).argmax(1)
            s = {
                "seed": sd, "best_epoch": cb.best_epoch, "epochs": len(cb.hist),
                "seconds": round(time.time() - t0, 1),
                "params": int(m.count_params()),
                "val_accuracy_all_classes": float((yp == yva).mean()),
                "val_macro_f1_measurable": float(f1_score(
                    yva, yp, labels=val_idxs, average="macro", zero_division=0)),
                "train_accuracy": float((tp == y).mean()),
                "generalization_gap": round(
                    float((tp == y).mean()) - float((yp == yva).mean()), 4),
                "per_epoch": cb.hist,
            }
            per_seed.append(s)
            print(f"  {cfg.name:<26} seed {sd:<5} valF1(measurable)="
                  f"{s['val_macro_f1_measurable']:.4f} "
                  f"valAcc(all)={s['val_accuracy_all_classes']:.4f} "
                  f"gap={s['generalization_gap']:+.4f} ({s['seconds']}s)", flush=True)
        agg = {
            "config": asdict(cfg),
            "seeds": per_seed,
            "val_macro_f1_measurable_mean": round(float(np.mean(
                [x["val_macro_f1_measurable"] for x in per_seed])), 4),
            "val_macro_f1_measurable_std": round(float(np.std(
                [x["val_macro_f1_measurable"] for x in per_seed])), 4),
            "val_accuracy_all_mean": round(float(np.mean(
                [x["val_accuracy_all_classes"] for x in per_seed])), 4),
            "generalization_gap_mean": round(float(np.mean(
                [x["generalization_gap"] for x in per_seed])), 4),
            "train_accuracy_mean": round(float(np.mean(
                [x["train_accuracy"] for x in per_seed])), 4),
        }
        results.append(agg)
        print(f"  -> {cfg.name:<26} mean valF1(measurable)="
              f"{agg['val_macro_f1_measurable_mean']:.4f} "
              f"+/-{agg['val_macro_f1_measurable_std']:.4f}", flush=True)
        (out / "sweep_results.json").write_text(json.dumps(results, indent=2),
                                                encoding="utf-8")

    ranked = sorted(results, key=lambda r: -r["val_macro_f1_measurable_mean"])
    win = ranked[0]
    sel = {
        "experiment": "exp_99",
        "dataset": str(data.relative_to(ROOT)).replace("\\", "/"),
        "dataset_variant": man["variant"],
        "auxiliary_included": man.get("auxiliary_included", True),
        "num_classes": n,
        "selected_config": win["config"]["name"],
        "selected_config_full": win["config"],
        "selection_metric": ("mean validation macro-F1 over the 68 classes that HAVE a "
                             "validation example, across seeds; the 31 classes without "
                             "validation data are excluded from selection and reported "
                             "as unmeasurable"),
        "classes_in_selection_scope": len(val_idxs),
        "classes_without_validation": scope["classes_without_val"],
        "selection_data": "official MS-ASL val only",
        "test_read_during_training": False,
        "seeds": list(args.seeds),
        "validation_metrics": {
            "macro_f1_measurable_mean": win["val_macro_f1_measurable_mean"],
            "macro_f1_measurable_std": win["val_macro_f1_measurable_std"],
            "accuracy_all_classes_mean": win["val_accuracy_all_mean"],
            "train_accuracy_mean": win["train_accuracy_mean"],
            "generalization_gap_mean": win["generalization_gap_mean"],
        },
        "checkpoints": {f"s{s['seed']}": f"{out.relative_to(ROOT).as_posix()}/checkpoints/"
                                           f"{win['config']['name']}_s{s['seed']}.keras"
                        for s in win["seeds"]},
        "ranking": [{"name": r["config"]["name"],
                     "dataset_variant": man["variant"],
                     "val_macro_f1_measurable_mean": r["val_macro_f1_measurable_mean"],
                     "val_macro_f1_measurable_std": r["val_macro_f1_measurable_std"],
                     "val_accuracy_all_mean": r["val_accuracy_all_mean"],
                     "generalization_gap_mean": r["generalization_gap_mean"]}
                    for r in ranked],
    }
    (out / "selected_config.json").write_text(json.dumps(sel, indent=2),
                                              encoding="utf-8")
    print(f"\nSELECTED: {win['config']['name']} (use_aux="
          f"{win['config']['use_aux']})")
    for i, r in enumerate(ranked, 1):
        print(f"  {i}. {r['config']['name']:<26} "
              f"{r['val_macro_f1_measurable_mean']:.4f} "
              f"+/-{r['val_macro_f1_measurable_std']:.4f} "
              f"gap={r['generalization_gap_mean']:+.4f}")


if __name__ == "__main__":
    main()
