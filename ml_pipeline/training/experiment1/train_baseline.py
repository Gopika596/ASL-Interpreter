#!/usr/bin/env python
"""Experiment 1: source-controlled baseline on the 100-class vocabulary.

What is different from the run that produced
`ml_pipeline/models/final100/`: only which training files are eligible. The
architecture, optimiser, class weighting, learning-rate schedule, selection
metric, epochs, patience, batch size and seeds are read from that run's saved
`selected_config.json` rather than chosen here, so this experiment cannot be
confused with a hyperparameter sweep. Nothing is tuned.

Corrected behaviour
-------------------
`ml_pipeline/training/experiment1/source_selection.py` resolves the exact file
list for the requested source mode before a single array is loaded. With
`--source-mode official-only` that is 705 official train sequences and zero
auxiliary ones. Under `official+auxiliary` it is the 896 the old recursive
loader always produced, which is what the previous `official-only` label
actually fitted.

Boundaries honoured here
------------------------
* The output layer always has all 100 declared label indices, even when a source
  policy leaves a label with zero training examples. The shortfall is reported,
  not removed.
* Validation is official-only and is the sole selection signal.
* The test split is not read. `frozen_candidate.json` is written when selection
  is complete and is the precondition for `evaluate_baseline.py`.
* Official train/val/test files are read-only here; nothing under
  `ml_pipeline/datasets/` is written.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import callbacks, layers, models  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.ml.preprocessing import augment_sequence  # noqa: E402
from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
PRIOR_CONFIG = ROOT / "ml_pipeline" / "models" / "final100" / "selected_config.json"
T, F = ss.MAX_LEN, 63
SEEDS = (42, 7)
SAVE_ATTEMPTS = 4


@dataclass
class Recipe:
    """Hyperparameters inherited verbatim from the prior selected config."""
    hidden: int
    layers_n: int
    dropout: float
    l2_kernel: float
    l2_recurrent: float
    class_weighting: str
    jitter: bool
    mirror: bool
    lr: float
    batch_size: int
    max_epochs: int
    patience: int


def recipe_from_prior(path=PRIOR_CONFIG):
    full = json.loads(Path(path).read_text(encoding="utf-8"))["selected_config_full"]
    return Recipe(**{k: full[k] for k in Recipe.__annotations__})


def build(recipe, n):
    rk = tf.keras.regularizers.l2(recipe.l2_kernel) if recipe.l2_kernel > 0 else None
    rr = (tf.keras.regularizers.l2(recipe.l2_recurrent)
          if recipe.l2_recurrent > 0 else None)
    blocks = [layers.Masking(mask_value=0.0, input_shape=(T, F))]
    for i in range(recipe.layers_n):
        blocks.append(layers.LSTM(recipe.hidden,
                                  return_sequences=i < recipe.layers_n - 1,
                                  kernel_regularizer=rk, recurrent_regularizer=rr))
        blocks.append(layers.Dropout(recipe.dropout))
    blocks.append(layers.Dense(n, activation="softmax", kernel_regularizer=rk))
    m = models.Sequential(blocks)
    m.compile(optimizer=tf.keras.optimizers.Adam(recipe.lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def class_weights(recipe, y, n):
    """Inverse-frequency weights, with untrained labels weighted zero.

    `np.bincount` cannot see a label with no training example, and the original
    recipe silently gave those labels the largest weight of all. They contribute
    no samples, so the weight is unobservable in the loss; it is set to 0.0 here
    so the saved configuration says what actually happened.
    """
    if recipe.class_weighting == "none":
        return None
    counts = np.bincount(y, minlength=n).astype(np.float64)
    w = np.zeros(n, dtype=np.float64)
    seen = counts > 0
    raw = y.size / (n * np.maximum(counts[seen], 1.0))
    if recipe.class_weighting == "sqrt_balanced":
        raw = np.sqrt(raw)
    w[seen] = raw
    return {i: float(w[i]) for i in range(n)}


class ValF1(callbacks.Callback):
    """Selects the checkpoint on validation measurable macro-F1 only."""

    def __init__(self, X, y, path, val_idxs, patience):
        super().__init__()
        self.X, self.y = X, y
        self.path, self.idxs, self.patience = path, val_idxs, patience
        self.best, self.best_epoch, self.wait, self.hist = -1.0, None, 0, []
        self.save_failures = []

    def on_epoch_end(self, epoch, logs=None):
        yp = self.model.predict(self.X, batch_size=512, verbose=0).argmax(1)
        mf = float(f1_score(self.y, yp, labels=self.idxs, average="macro",
                            zero_division=0))
        self.hist.append({
            "epoch": epoch + 1,
            "train_loss": round(float(logs.get("loss", np.nan)), 6),
            "train_accuracy": round(float(logs.get("accuracy", np.nan)), 6),
            "val_loss": round(float(logs.get("val_loss", np.nan)), 6),
            "val_accuracy_all": round(float((yp == self.y).mean()), 6),
            "val_macro_f1_measurable": round(mf, 6),
        })
        if mf > self.best:
            self.best, self.best_epoch, self.wait = mf, epoch + 1, 0
            save_checkpoint(self.model, self.path, self.save_failures)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


def save_checkpoint(model, path, failures):
    """Write a checkpoint, tolerating a transient Windows file-handle lock.

    Repeatedly overwriting the same .keras path intermittently fails with
    `OSError: [Errno 22]` on this host, which is a lock on the previous write
    and not a training problem. The fallback writes to a sibling temporary name
    and renames it into place. The caller loads the checkpoint back before it
    is used, so a silently bad file cannot reach the reported metrics.
    """
    path = Path(path)
    for attempt in range(SAVE_ATTEMPTS):
        try:
            model.save(str(path))
            if path.is_file() and path.stat().st_size > 0:
                return
            raise OSError(f"checkpoint {path} is missing or empty after save")
        except OSError as exc:
            if attempt == SAVE_ATTEMPTS - 1:
                raise
            failures.append({"path": str(path), "attempt": attempt + 1,
                             "error": f"{type(exc).__name__}: {exc}"})
            tmp = path.with_name(f"{path.stem}__tmp{attempt}.keras")
            try:
                model.save(str(tmp))
                os.replace(tmp, path)
                if path.is_file() and path.stat().st_size > 0:
                    return
            except OSError:
                if tmp.is_file():
                    tmp.unlink()
            time.sleep(1.5 * (attempt + 1))


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-mode", default="official-only",
                    choices=sorted(ss.SOURCE_MODES))
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--name", default=None,
                    help="run label; defaults to the source mode")
    args = ap.parse_args()

    data, out = args.data.resolve(), args.out.resolve()
    run = args.name or args.source_mode
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    recipe = recipe_from_prior()
    if args.max_epochs:
        recipe.max_epochs = args.max_epochs
    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)

    ss.reset_audit()
    print(f"EXPERIMENT 1  source mode = {args.source_mode}", flush=True)
    print("Loading train under an explicit source policy, then official val. "
          "The test split is never read here.", flush=True)
    Xtr, ytr, kept, tr_summary = ss.load_training_arrays(
        data, args.source_mode, labels, manifest)
    Xva, yva, _, va_summary = ss.load_evaluation_arrays(data, "val", labels)
    checks = ss.cross_check_against_manifest(data, manifest, args.source_mode,
                                             labels, kept, tr_summary)

    val_counts = manifest["per_class_counts"]["val"]
    val_idxs = [labels.index(g) for g in labels if val_counts.get(g, 0) >= 1]
    present = sorted(set(s.gloss for s in kept))
    untrained = sorted(set(labels) - set(present))

    print(f"  train {Xtr.shape} from {tr_summary['by_source']}", flush=True)
    print(f"  val   {Xva.shape} from {va_summary['by_source']}", flush=True)
    print(f"  output labels {n} | classes with train data {len(present)} | "
          f"labels with zero train examples {len(untrained)}: {untrained}",
          flush=True)
    print(f"  selection scope {len(val_idxs)} classes that have a val example",
          flush=True)
    if not checks["pass"]:
        raise SystemExit(f"source cross-check failed: {checks['failures']}")
    print(f"  source cross-check PASS (expected {checks['expected_total_for_mode']}"
          f" samples for {args.source_mode})", flush=True)

    weights = class_weights(recipe, ytr, n)
    per_seed = []
    for sd in args.seeds:
        random.seed(sd)
        np.random.seed(sd)
        tf.random.set_seed(sd)
        parts, ys = [Xtr], [ytr]
        if recipe.jitter or recipe.mirror:
            a = augment_sequence(Xtr, np.random.default_rng(seed=sd))
            n0 = Xtr.shape[0]
            if recipe.jitter:
                parts.append(a[n0:2 * n0])
                ys.append(ytr)
            if recipe.mirror:
                parts.append(a[2 * n0:3 * n0])
                ys.append(ytr)
        X = np.concatenate(parts)
        y = np.concatenate(ys)
        ck = out / "checkpoints" / f"{run}_s{sd}.keras"
        m = build(recipe, n)
        cb = ValF1(Xva, yva, str(ck), val_idxs, recipe.patience)
        t0 = time.time()
        m.fit(X, y, validation_data=(Xva, yva), epochs=recipe.max_epochs,
              batch_size=recipe.batch_size, class_weight=weights,
              callbacks=[cb, callbacks.ReduceLROnPlateau(
                  monitor="val_loss", mode="min", factor=0.5, patience=3,
                  min_lr=1e-5, verbose=0)],
              verbose=0, shuffle=True)
        best = models.load_model(ck)
        pv = best.predict(Xva, batch_size=512, verbose=0).argmax(1)
        pt = best.predict(X, batch_size=512, verbose=0).argmax(1)
        row = {
            "seed": sd,
            "best_epoch": cb.best_epoch,
            "epochs_run": len(cb.hist),
            "seconds": round(time.time() - t0, 1),
            "params": int(best.count_params()),
            "fit_samples": int(X.shape[0]),
            "val_accuracy_all_classes": round(float((pv == yva).mean()), 4),
            "val_macro_f1_measurable": round(float(f1_score(
                yva, pv, labels=val_idxs, average="macro", zero_division=0)), 4),
            "train_accuracy": round(float((pt == y).mean()), 4),
            "generalization_gap": round(
                float((pt == y).mean()) - float((pv == yva).mean()), 4),
            "checkpoint_sha256": file_sha256(ck),
            "checkpoint_bytes": ck.stat().st_size,
            "checkpoint_save_retries": len(cb.save_failures),
            "per_epoch": cb.hist,
        }
        per_seed.append(row)
        print(f"  seed {sd:<4} valF1(measurable)={row['val_macro_f1_measurable']:.4f}"
              f"  valAcc(all)={row['val_accuracy_all_classes']:.4f}"
              f"  gap={row['generalization_gap']:+.4f}  ({row['seconds']}s)",
              flush=True)

    primary = per_seed[0]
    source_rec = ss.source_manifest(
        data.as_posix(), labels, {"train": tr_summary, "val": va_summary}, checks)
    source_rec["selected_files"] = [s.relative_path for s in kept]
    source_rec["splits_read_by_this_run"] = ss.audit_log()
    source_rec["test_split_read"] = any(e["split"] == "test"
                                        for e in ss.audit_log())
    source_rec["dataset_manifest"] = data.relative_to(ROOT).as_posix() + \
        "/manifest.json"
    (out / "source_manifest.json").write_text(
        json.dumps(source_rec, indent=2), encoding="utf-8")

    config = {
        "experiment": "experiment1_source_controlled_baseline",
        "run": run,
        "source_mode": args.source_mode,
        "dataset": data.relative_to(ROOT).as_posix(),
        "dataset_variant": manifest.get("variant"),
        "auxiliary_included": args.source_mode != "official-only",
        "hyperparameters_source": PRIOR_CONFIG.relative_to(ROOT).as_posix(),
        "hyperparameters_unchanged_from_prior_run": True,
        "recipe": asdict(recipe),
        "seeds": list(args.seeds),
        "num_classes": n,
        "classes_with_train_examples": len(present),
        "labels_with_zero_train_examples": untrained,
        "selection_metric": (
            "mean validation macro-F1 over the classes that have a validation "
            "example, across seeds"),
        "classes_in_selection_scope": len(val_idxs),
        "selection_data": "official MS-ASL val only",
        "test_read_during_training": False,
        "production_inference_changed": False,
        "dataset_files_modified": False,
        "checkpoints": {
            f"s{r['seed']}": (out / "checkpoints" /
                               f"{run}_s{r['seed']}.keras").relative_to(
                                   ROOT).as_posix()
            for r in per_seed},
        "primary_seed": primary["seed"],
    }
    (out / "training_config.json").write_text(json.dumps(config, indent=2),
                                               encoding="utf-8")

    metrics = {
        "run": run,
        "source_mode": args.source_mode,
        "train_samples": tr_summary["samples_loaded"],
        "train_by_source": tr_summary["by_source"],
        "val_samples": va_summary["samples_loaded"],
        "per_seed": per_seed,
        "val_macro_f1_measurable_mean": round(float(np.mean(
            [r["val_macro_f1_measurable"] for r in per_seed])), 4),
        "val_macro_f1_measurable_std": round(float(np.std(
            [r["val_macro_f1_measurable"] for r in per_seed])), 4),
        "val_accuracy_all_classes_mean": round(float(np.mean(
            [r["val_accuracy_all_classes"] for r in per_seed])), 4),
        "train_accuracy_mean": round(float(np.mean(
            [r["train_accuracy"] for r in per_seed])), 4),
        "generalization_gap_mean": round(float(np.mean(
            [r["generalization_gap"] for r in per_seed])), 4),
        "test_evaluated": False,
    }
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2),
                                                 encoding="utf-8")

    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "source_mode", "seed", "epoch", "train_loss",
                    "train_accuracy", "val_loss", "val_accuracy_all",
                    "val_macro_f1_measurable", "is_selected_checkpoint"])
        for r in per_seed:
            for e in r["per_epoch"]:
                w.writerow([run, args.source_mode, r["seed"], e["epoch"],
                            e["train_loss"], e["train_accuracy"], e["val_loss"],
                            e["val_accuracy_all"], e["val_macro_f1_measurable"],
                            int(e["epoch"] == r["best_epoch"])])

    shutil.copy2(out / "checkpoints" / f"{run}_s{primary['seed']}.keras",
                 out / "word_model.keras")
    (out / "word_labels.json").write_text(json.dumps(labels, indent=2),
                                          encoding="utf-8")

    frozen = {
        "frozen": True,
        "run": run,
        "source_mode": args.source_mode,
        "label_space": labels,
        "selected_on": "validation macro-F1 over the measurable scope only",
        "selection_complete": True,
        "hyperparameters_tuned": False,
        "test_seen_during_selection": False,
        "test_split": "official MS-ASL test, to be read exactly once by "
                      "evaluate_baseline.py now that selection is frozen",
        "model": (out / "word_model.keras").relative_to(ROOT).as_posix(),
        "seed_checkpoints": config["checkpoints"],
        "validation_metrics": {
            k: metrics[k] for k in
            ("val_macro_f1_measurable_mean", "val_macro_f1_measurable_std",
             "val_accuracy_all_classes_mean", "train_accuracy_mean",
             "generalization_gap_mean")},
    }
    (out / "frozen_candidate.json").write_text(json.dumps(frozen, indent=2),
                                               encoding="utf-8")

    print(f"\nmean valF1(measurable) = {metrics['val_macro_f1_measurable_mean']:.4f}"
          f" +/-{metrics['val_macro_f1_measurable_std']:.4f}", flush=True)
    print(f"mean valAcc(all)       = "
          f"{metrics['val_accuracy_all_classes_mean']:.4f}", flush=True)
    print(f"mean gap               = {metrics['generalization_gap_mean']:+.4f}",
          flush=True)
    print(f"\nwrote model, config, source manifest, metrics and curves to {out}")


if __name__ == "__main__":
    main()