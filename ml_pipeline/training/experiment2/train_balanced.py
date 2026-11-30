#!/usr/bin/env python
"""Experiment 2, step 2: train the balanced-sampling arm.

This is the experiment 1 baseline with exactly one thing changed: how the
training batches are drawn.

Held identical to the experiment 1 baseline, by construction:

* the recipe is read from the saved experiment 1 `training_config.json`, not
  retyped, so hidden width, depth, dropout, regularisation, learning rate,
  batch size, epochs, patience and seeds cannot drift;
* the checkpoint-selection callback is imported from experiment 1 rather than
  reimplemented, so "select on validation measurable macro-F1, never test" is
  the same code path;
* the same `ValF1` patience, the same `ReduceLROnPlateau` schedule;
* the same source selection (`official-only`), the same 705 sequences, the same
  100-label vocabulary, the same seeds.

Changed, as the treatment itself:

* training batches are drawn uniformly over the 94 labels that have data,
  instead of walking the 705 sequences once each;
* `class_weight` becomes uniform. This part of the treatment is not optional:
  keeping inverse-frequency weights on top of balanced sampling would apply the
  rebalancing twice, and the comparison against experiment 1 would then be
  between "balanced once" and "balanced twice".

Epoch size is held at 705 so the number of gradient steps per epoch and the
batch count match the baseline. That isolates the treatment to the *distribution*
of labels inside an epoch rather than the amount of compute.

Nothing is written to disk except this experiment's own output directory. The
sampler draws indices; it never copies a sequence.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import callbacks, models, utils as keras_utils  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment1.train_baseline import (  # noqa: E402
    Recipe,
    ValF1,
    build,
    file_sha256,
    save_checkpoint,
)
from ml_pipeline.training.experiment2.balanced_sampling import (  # noqa: E402
    BalancedBatchSequence,
    assert_train_only,
)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_balanced"
EXP1_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"


def recipe_from_experiment1():
    """The exact recipe experiment 1 was trained with.

    Read from its saved configuration rather than retyped here, so the two arms
    cannot silently diverge.
    """
    cfg = json.loads((EXP1_DIR / "training_config.json").read_text(encoding="utf-8"))
    saved = dict(cfg["recipe"])
    missing = set(Recipe.__annotations__) - set(saved)
    if missing:
        raise SystemExit(
            f"experiment 1 recipe is missing fields {sorted(missing)}; cannot "
            "guarantee an identical arm")
    return Recipe(**{k: saved[k] for k in Recipe.__annotations__}), saved, cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--max-epochs", type=int, default=None)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    recipe, saved_recipe, exp1_cfg = recipe_from_experiment1()
    max_epochs = args.max_epochs or recipe.max_epochs
    seeds = exp1_cfg["seeds"]

    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)

    ss.reset_audit()
    print("EXPERIMENT 2  balanced batch sampling", flush=True)
    print("Loading train under the same official-only policy as experiment 1. "
          "The test split is never read here.", flush=True)
    Xtr, ytr, kept, tr_summary = ss.load_training_arrays(
        data, "official-only", labels, manifest)
    Xva, yva, _, va_summary = ss.load_evaluation_arrays(data, "val", labels)
    checks = ss.cross_check_against_manifest(data, manifest, "official-only",
                                             labels, kept, tr_summary)
    if not checks["pass"]:
        raise SystemExit(f"source cross-check failed: {checks['failures']}")

    val_counts = manifest["per_class_counts"]["val"]
    val_idxs = [labels.index(g) for g in labels if val_counts.get(g, 0) >= 1]

    if tr_summary["samples_loaded"] != 705:
        raise SystemExit(
            f"expected the experiment 1 training set of 705 sequences, got "
            f"{tr_summary['samples_loaded']}; the control is broken")

    print(f"  train {Xtr.shape} from {tr_summary['by_source']}", flush=True)
    print(f"  val   {Xva.shape} from {va_summary['by_source']}", flush=True)
    print("  same source selection and same 705 sequences as experiment 1",
          flush=True)

    per_seed = []
    sampler_summaries = []
    for sd in seeds:
        # All three seeds, matching experiment 1 exactly. Omitting the Python
        # `random` seed made this arm irreproducible across processes
        # (validation macro-F1 ranged 0.124-0.162 over eight identical
        # invocations): Keras's SeedGenerator draws from the Python `random`
        # module, so leaving it unseeded leaks process entropy into dropout.
        # The fixed random seed the experiment calls for has to cover it.
        random.seed(sd)
        np.random.seed(sd)
        tf.random.set_seed(sd)
        keras_utils.set_random_seed(sd)
        seq = BalancedBatchSequence(Xtr, ytr, batch_size=recipe.batch_size,
                                    seed=sd, epoch_size=Xtr.shape[0],
                                    labels=labels)
        assert assert_train_only(seq, n)
        if seq.X is not Xtr:
            raise SystemExit("sampler was handed an array other than the train set")

        model = build(recipe, n)
        ckpt = out / "checkpoints" / f"balanced_official-only_s{sd}.keras"
        cb = ValF1(Xva, yva, str(ckpt), val_idxs, recipe.patience)
        lr_sched = callbacks.ReduceLROnPlateau(
            monitor="val_loss", mode="min", factor=0.5, patience=3,
            min_lr=1e-5, verbose=0)
        t0 = time.time()
        # Epochs are driven here rather than by fit(epochs=...) because Keras
        # routes a Sequence through a PyDataset adapter, and two identical
        # invocations through that adapter disagreed (validation macro-F1
        # 0.1422 vs 0.1553) while the experiment 1 baseline stayed bit-identical
        # across four runs on the plain array path. Fitting each epoch's
        # balanced index array directly keeps this arm on the same deterministic
        # code path as the baseline it is compared against. ValF1 and the LR
        # schedule are single instances reused across calls, so patience state
        # and best-epoch bookkeeping carry across epochs exactly as they would
        # inside one fit call.
        for _ in range(max_epochs):
            seq.on_epoch_begin()
            idx = seq._permutation
            model.fit(
                Xtr[idx], ytr[idx],
                validation_data=(Xva, yva),
                epochs=1,
                class_weight=None,
                shuffle=False,
                callbacks=[cb, lr_sched],
                verbose=0)
            seq.on_epoch_end()
            if cb.wait >= recipe.patience:
                break
        best = models.load_model(out / "checkpoints" /
                                 f"balanced_official-only_s{sd}.keras")
        pv = best.predict(Xva, batch_size=512, verbose=0).argmax(1)
        pt = best.predict(Xtr, batch_size=512, verbose=0).argmax(1)
        acc_tr = float((pt == ytr).mean())
        acc_va = float((pv == yva).mean())
        row = {
            "seed": sd,
            "best_epoch": cb.best_epoch,
            "epochs_run": len(cb.hist),
            "seconds": round(time.time() - t0, 1),
            "params": int(best.count_params()),
            "epoch_size": seq.epoch_size,
            "batches_per_epoch": len(seq),
            "val_accuracy_all_classes": round(acc_va, 4),
            "val_macro_f1_measurable": round(float(f1_score(
                yva, pv, labels=val_idxs, average="macro", zero_division=0)), 4),
            "train_accuracy": round(acc_tr, 4),
            "generalization_gap": round(acc_tr - acc_va, 4),
            "checkpoint_sha256": file_sha256(
                out / "checkpoints" / f"balanced_official-only_s{sd}.keras"),
            "checkpoint_bytes": (out / "checkpoints" /
                                 f"balanced_official-only_s{sd}.keras").stat().st_size,
            "checkpoint_save_retries": len(cb.save_failures),
            "per_epoch": cb.hist,
        }
        per_seed.append(row)
        sampler_summaries.append(seq.summary())
        print(f"  seed {sd:<4} valF1(measurable)={row['val_macro_f1_measurable']:.4f}"
              f"  valAcc(all)={row['val_accuracy_all_classes']:.4f}"
              f"  gap={row['generalization_gap']:+.4f}  ({row['seconds']}s)",
              flush=True)
        print(f"          unique sequences/epoch="
              f"{sampler_summaries[-1]['unique_sequences_per_epoch_mean']}"
              f" of {seq.epoch_size} available", flush=True)

    primary = per_seed[0]
    cfg = {
        "experiment": "experiment2_class_balancing",
        "step": "2-train",
        "treatment": "uniform-over-classes batch sampling, in memory",
        "source_mode": "official-only",
        "dataset": data.relative_to(ROOT).as_posix(),
        "vocabulary_size": n,
        "train_sequences": tr_summary["samples_loaded"],
        "auxiliary_included": False,
        "recipe_source": "ml_pipeline/models/exp_100_source_baseline/"
                         "training_config.json",
        "recipe": saved_recipe,
        "recipe_identical_to_experiment_1": saved_recipe == exp1_cfg["recipe"],
        "seeds": seeds,
        "class_weight": None,
        "class_weight_rationale": (
            "uniform, because balanced sampling already equalises the per-label "
            "budget; keeping inverse-frequency weights would balance twice"),
        "shuffle": False,
        "shuffle_rationale": "the sequence object shuffles its own indices",
        "epoch_size": Xtr.shape[0],
        "epoch_size_matches_experiment_1": Xtr.shape[0] == 705,
        "batch_size": recipe.batch_size,
        "selection_metric": exp1_cfg["selection_metric"],
        "classes_in_selection_scope": len(val_idxs),
        "selection_data": "official MS-ASL val only",
        "test_read_during_training": False,
        "production_inference_changed": False,
        "dataset_files_modified": False,
        "samples_duplicated_on_disk": False,
        "sampler": sampler_summaries[0],
        "sampler_per_seed": sampler_summaries,
        "labels_never_sampled": sampler_summaries[0]["classes_never_sampled"],
        "labels_with_zero_train_examples": tr_summary["classes_with_zero_samples"],
        "checkpoints": {
            f"s{r['seed']}": (out / "checkpoints" /
                               f"balanced_official-only_s{r['seed']}.keras"
                               ).relative_to(ROOT).as_posix()
            for r in per_seed},
        "primary_seed": primary["seed"],
    }
    (out / "training_config.json").write_text(json.dumps(cfg, indent=2),
                                              encoding="utf-8")

    metrics = {
        "run": "balanced-official-only",
        "treatment": "uniform-over-classes batch sampling",
        "train_sequences_available": tr_summary["samples_loaded"],
        "train_samples_seen_per_epoch": Xtr.shape[0],
        "unique_sequences_per_epoch_mean": sampler_summaries[0][
            "unique_sequences_per_epoch_mean"],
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
        w.writerow(["run", "treatment", "seed", "epoch", "train_loss",
                    "train_accuracy", "val_loss", "val_accuracy_all",
                    "val_macro_f1_measurable", "is_selected_checkpoint"])
        for r in per_seed:
            for e in r["per_epoch"]:
                w.writerow(["balanced-official-only", "balanced-sampling",
                            r["seed"], e["epoch"], e["train_loss"],
                            e["train_accuracy"], e["val_loss"],
                            e["val_accuracy_all"], e["val_macro_f1_measurable"],
                            int(e["epoch"] == r["best_epoch"])])

    shutil.copy2(out / "checkpoints" /
                 f"balanced_official-only_s{primary['seed']}.keras",
                 out / "word_model.keras")
    (out / "word_labels.json").write_text(json.dumps(labels, indent=2),
                                          encoding="utf-8")

    frozen = {
        "frozen": True,
        "run": "balanced-official-only",
        "label_space": labels,
        "treatment": "uniform-over-classes batch sampling",
        "selected_on": "validation macro-F1 over the measurable scope only",
        "selection_complete": True,
        "hyperparameters_tuned": False,
        "test_seen_during_selection": False,
        "test_split": "official MS-ASL test, read once by evaluate_balanced.py "
                      "now that selection is frozen",
        "model": (out / "word_model.keras").relative_to(ROOT).as_posix(),
        "seed_checkpoints": cfg["checkpoints"],
        "validation_metrics": {
            k: metrics[k] for k in
            ("val_macro_f1_measurable_mean", "val_macro_f1_measurable_std",
             "val_accuracy_all_classes_mean", "train_accuracy_mean",
             "generalization_gap_mean")},
    }
    (out / "frozen_candidate.json").write_text(json.dumps(frozen, indent=2),
                                               encoding="utf-8")

    print(f"\nmean valF1(measurable) = {metrics['val_macro_f1_measurable_mean']:.4f}"
          f" +/-{metrics['val_macro_f1_measurable_std']:.4f}")
    print(f"mean valAcc(all)       = "
          f"{metrics['val_accuracy_all_classes_mean']:.4f}")
    print(f"mean gap               = {metrics['generalization_gap_mean']:+.4f}")
    print(f"\nexperiment 1 baseline for reference: valF1 0.1349 +/-0.0198, "
          f"gap +0.5040")
    print(f"wrote model, config, sampler record, metrics and curves to {out}")


if __name__ == "__main__":
    main()
