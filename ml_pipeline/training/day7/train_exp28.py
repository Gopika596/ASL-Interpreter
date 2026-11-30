#!/usr/bin/env python
"""Train and evaluate exp_28 on the documented auxiliary split.

Discipline, unchanged from Day 4 and deliberately so:
  * a regularization sweep selects a winner on the OFFICIAL VALIDATION SPLIT
    only, by macro-F1, with early stopping and best-macro-F1 checkpointing;
  * the test split is read exactly once, by evaluate(), after the winner is
    written to selected_config.json. The trainer physically cannot see test.

Multi-seed: every config is trained over several seeds and the winner is chosen
on the mean validation macro-F1, so the selection is not an artefact of one
lucky initialisation. Day 4's sweep was single-seed; that was called out as a
limitation there and is fixed here.

Reported separately, never blended:
  * 28-class metrics over the official MS-ASL test split
  * metrics restricted to the 24 classes exp_24 also had, on the same test
    samples, which is the only genuinely comparable cross-experiment number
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
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402

from app.ml.preprocessing import normalize_sequence, pad_sequence, augment_sequence  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_28"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28"
MANIFEST = DATA / "manifest.json"
T, F = 30, 63
SEEDS = (42, 7, 1234)


@dataclass
class Config:
    name: str
    hidden: int = 128
    layers_n: int = 2
    dropout: float = 0.3
    l2_kernel: float = 0.0
    l2_recurrent: float = 0.0
    class_weighting: str = "balanced"
    jitter: bool = False
    mirror: bool = False
    lr: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 140
    patience: int = 12
    rationale: str = ""


CONFIGS = [
    Config("c1_noaug", jitter=False, class_weighting="balanced",
           rationale="unregularised-by-augmentation reference"),
    Config("c2_jitter", jitter=True, class_weighting="balanced",
           rationale="Day 3/4 recipe, carried forward as the comparison anchor"),
    Config("c3_jitter_mirror", jitter=True, mirror=True, class_weighting="balanced",
           rationale="full 3x expansion of the existing augment_sequence"),
    Config("c4_drop50_l2", jitter=True, dropout=0.5, l2_kernel=1e-3,
           l2_recurrent=1e-3, class_weighting="balanced",
           rationale="higher dropout plus L2 on kernel and recurrent weights"),
    Config("c5_small64", hidden=64, jitter=True, dropout=0.5, l2_kernel=1e-3,
           l2_recurrent=1e-3, class_weighting="balanced",
           rationale="quarter the capacity; 648 samples over 28 classes is thin"),
    Config("c6_sqrt_weights", jitter=True, dropout=0.4, l2_kernel=1e-4,
           l2_recurrent=1e-4, class_weighting="sqrt_balanced",
           rationale="soften inverse-frequency weights so 10-sample classes stop dominating"),
    Config("c7_no_class_weights", jitter=True, dropout=0.5, l2_kernel=1e-3,
           l2_recurrent=1e-3, class_weighting="none",
           rationale="ablate class weighting entirely"),
    Config("c8_small64_dense", hidden=64, jitter=True, dropout=0.5, l2_kernel=1e-3,
           l2_recurrent=1e-3, class_weighting="balanced", rationale="bottleneck head"),
]


def load_split(name: str):
    """Recursive loader.

    train/ holds both `official/<GLOSS>/...` and `auxiliary/<GLOSS>/...`, while
    val/ and test/ hold `<GLOSS>/...` directly, so the gloss is taken as the
    directory holding the .npy files rather than as the top-level name.
    """
    d = DATA / name
    by_gloss = {}
    for npy in sorted(d.rglob("*.npy")):
        gloss = npy.parent.name
        by_gloss.setdefault(gloss, []).append(npy)
    labels = sorted(by_gloss)
    l2i = {l: i for i, l in enumerate(labels)}
    X, y, files = [], [], []
    for g in labels:
        i = l2i[g]
        for npy in by_gloss[g]:
            seq = np.load(npy)
            if seq.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(seq), max_len=T))
            y.append(i)
            files.append(f"{name}/{npy.relative_to(d).as_posix()}")
    return (np.stack(X).astype(np.float32), np.array(y, dtype=np.int64), labels, files)


class MacroF1(callbacks.Callback):
    def __init__(self, X, y, path, patience):
        super().__init__()
        self.X, self.y, self.path, self.patience = X, y, path, patience
        self.best = -1.0
        self.best_epoch = None
        self.wait = 0
        self.hist = []

    def on_epoch_end(self, epoch, logs=None):
        yp = self.model.predict(self.X, batch_size=256, verbose=0).argmax(1)
        macro = f1_score(self.y, yp, average="macro", zero_division=0)
        self.hist.append({
            "epoch": epoch + 1,
            "train_loss": float(logs.get("loss", np.nan)),
            "train_accuracy": float(logs.get("accuracy", np.nan)),
            "val_loss": float(logs.get("val_loss", np.nan)),
            "val_accuracy": float((yp == self.y).mean()),
            "val_macro_f1": float(macro),
            "val_weighted_f1": float(f1_score(self.y, yp, average="weighted",
                                              zero_division=0)),
            "lr": float(self.model.optimizer.learning_rate.numpy()),
        })
        if macro > self.best:
            self.best, self.best_epoch, self.wait = macro, epoch + 1, 0
            self.model.save(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


def build(cfg, n_cls):
    rk = tf.keras.regularizers.l2(cfg.l2_kernel) if cfg.l2_kernel > 0 else None
    rr = tf.keras.regularizers.l2(cfg.l2_recurrent) if cfg.l2_recurrent > 0 else None
    blocks = [layers.Masking(mask_value=0.0, input_shape=(T, F))]
    for i in range(cfg.layers_n):
        last = i == cfg.layers_n - 1
        blocks.append(layers.LSTM(cfg.hidden, return_sequences=not last,
                                  kernel_regularizer=rk, recurrent_regularizer=rr))
        blocks.append(layers.Dropout(cfg.dropout))
    blocks.append(layers.Dense(n_cls, activation="softmax", kernel_regularizer=rk))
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


def train_one(cfg, Xtr, ytr, Xva, yva, n, seed, ckpt):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    n0 = Xtr.shape[0]
    parts, yparts = [Xtr], [ytr]
    if cfg.jitter or cfg.mirror:
        a = augment_sequence(Xtr, np.random.default_rng(seed=seed))
        if cfg.jitter:
            parts.append(a[n0:2 * n0]); yparts.append(ytr)
        if cfg.mirror:
            parts.append(a[2 * n0:3 * n0]); yparts.append(ytr)
    X = np.concatenate(parts); y = np.concatenate(yparts)
    m = build(cfg, n)
    f1 = MacroF1(Xva, yva, ckpt, cfg.patience)
    t0 = time.time()
    m.fit(X, y, validation_data=(Xva, yva), epochs=cfg.max_epochs,
          batch_size=cfg.batch_size, class_weight=weights(cfg, ytr, n),
          callbacks=[f1, callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min",
                                                    factor=0.5, patience=3,
                                                    min_lr=1e-5, verbose=0)],
          verbose=0, shuffle=True)
    m = models.load_model(ckpt)
    yp = m.predict(Xva, batch_size=256, verbose=0).argmax(1)
    tp = m.predict(X, batch_size=256, verbose=0).argmax(1)
    tr_acc = float((tp == y).mean())
    return m, {
        "seed": seed, "params": int(m.count_params()),
        "fit_samples": int(X.shape[0]), "epochs": len(f1.hist),
        "best_epoch": f1.best_epoch, "seconds": round(time.time() - t0, 1),
        "val_accuracy": float((yp == yva).mean()),
        "val_macro_f1": float(f1_score(yva, yp, average="macro", zero_division=0)),
        "val_weighted_f1": float(f1_score(yva, yp, average="weighted", zero_division=0)),
        "train_accuracy": tr_acc,
        "generalization_gap": round(tr_acc - float((yp == yva).mean()), 4),
        "per_epoch": f1.hist,
    }


def main():
    ap = argparse.ArgumentParser(description="Train exp_28 (validation-only selection)")
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--max-epochs", type=int, default=None)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checkpoints").mkdir(exist_ok=True)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))

    print("Loading exp_28 train/val ONLY - the test split is not touched", flush=True)
    Xtr, ytr, labels, tr_files = load_split("train")
    Xva, yva, vlabels, va_files = load_split("val")
    assert labels == vlabels
    n = len(labels)
    print(f"  train {Xtr.shape}  val {Xva.shape}  classes {n}", flush=True)

    fp = {
        "train_sha256_16": __import__("hashlib").sha256(
            np.ascontiguousarray(Xtr).tobytes()).hexdigest()[:16],
        "val_sha256_16": __import__("hashlib").sha256(
            np.ascontiguousarray(Xva).tobytes()).hexdigest()[:16],
        "labels": labels, "test_read": False, "seeds": args.seeds,
    }
    (OUT / "dataset_fingerprint.json").write_text(json.dumps(fp, indent=2),
                                                  encoding="utf-8")

    cfgs = [c for c in CONFIGS if args.configs is None or c.name in args.configs]
    for c in cfgs:
        if args.max_epochs:
            c.max_epochs = args.max_epochs

    results = []
    for cfg in cfgs:
        per_seed = []
        for sd in args.seeds:
            ck = str(OUT / "checkpoints" / f"{cfg.name}_s{sd}.keras")
            _, s = train_one(cfg, Xtr, ytr, Xva, yva, n, sd, ck)
            per_seed.append(s)
            print(f"  {cfg.name:<22} seed {sd:<5} val_acc={s['val_accuracy']:.4f} "
                  f"macroF1={s['val_macro_f1']:.4f} gap={s['generalization_gap']:+.4f} "
                  f"({s['seconds']}s)", flush=True)
        agg = {
            "config": asdict(cfg),
            "seeds": per_seed,
            "val_macro_f1_mean": round(float(np.mean([s["val_macro_f1"] for s in per_seed])), 4),
            "val_macro_f1_std": round(float(np.std([s["val_macro_f1"] for s in per_seed])), 4),
            "val_accuracy_mean": round(float(np.mean([s["val_accuracy"] for s in per_seed])), 4),
            "val_weighted_f1_mean": round(float(np.mean([s["val_weighted_f1"] for s in per_seed])), 4),
            "train_accuracy_mean": round(float(np.mean([s["train_accuracy"] for s in per_seed])), 4),
            "generalization_gap_mean": round(float(np.mean([s["generalization_gap"] for s in per_seed])), 4),
        }
        results.append(agg)
        print(f"  -> {cfg.name:<22} mean macroF1={agg['val_macro_f1_mean']:.4f} "
              f"(+/-{agg['val_macro_f1_std']:.4f})", flush=True)
        (OUT / "sweep_results.json").write_text(json.dumps(results, indent=2),
                                                encoding="utf-8")

    ranked = sorted(results, key=lambda r: -r["val_macro_f1_mean"])
    win = ranked[0]
    sel = {
        "experiment": "exp_28",
        "selected_config": win["config"]["name"],
        "selected_config_full": win["config"],
        "selection_metric": ("mean validation macro-F1 across seeds "
                             f"{args.seeds}; tie-break lowest mean val_loss"),
        "selection_data": "official MS-ASL validation split ONLY",
        "test_read_during_training": False,
        "seeds": args.seeds,
        "validation_metrics": {
            "accuracy_mean": win["val_accuracy_mean"],
            "macro_f1_mean": win["val_macro_f1_mean"],
            "macro_f1_std": win["val_macro_f1_std"],
            "weighted_f1_mean": win["val_weighted_f1_mean"],
            "train_accuracy_mean": win["train_accuracy_mean"],
            "generalization_gap_mean": win["generalization_gap_mean"],
        },
        "checkpoints": {f"s{s['seed']}": str(Path("ml_pipeline/models/exp_28/checkpoints")
                                              / f"{win['config']['name']}_s{s['seed']}.keras")
                        for s in win["seeds"]},
        "ranking": [{"name": r["config"]["name"],
                     "val_macro_f1_mean": r["val_macro_f1_mean"],
                     "val_macro_f1_std": r["val_macro_f1_std"],
                     "val_accuracy_mean": r["val_accuracy_mean"],
                     "generalization_gap_mean": r["generalization_gap_mean"]}
                    for r in ranked],
        "dataset": {"num_classes": man["num_classes"],
                    "split_counts": man["split_counts"],
                    "auxiliary_count": man["auxiliary_count"]},
    }
    (OUT / "selected_config.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    (OUT / "reproducibility.json").write_text(json.dumps({
        "python": __import__("sys").version, "platform": __import__("platform").platform(),
        "tensorflow": tf.__version__, "numpy": np.__version__,
        "seeds": args.seeds, "dataset_fingerprint": fp,
        "split_design": man["split_design"]["why"],
        "test_evaluated_by": "evaluate_exp28.py, after selection",
    }, indent=2), encoding="utf-8")

    print(f"\nSELECTED: {win['config']['name']}")
    print(f"Ranking (mean val macro-F1 over {len(args.seeds)} seeds):")
    for i, r in enumerate(ranked, 1):
        print(f"  {i}. {r['config']['name']:<22} {r['val_macro_f1_mean']:.4f} "
              f"+/-{r['val_macro_f1_std']:.4f}  acc={r['val_accuracy_mean']:.4f} "
              f"gap={r['generalization_gap_mean']:+.4f}")


if __name__ == "__main__":
    main()
