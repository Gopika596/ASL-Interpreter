#!/usr/bin/env python
"""Experiment 3: official-only vs official + auxiliary, as a matched pair.

This is the comparison the diagnosis ranked first and that experiment 1
explicitly deferred. Both arms run in one process, through one code path, with
one recipe object and one seed list, so the only thing that differs is the
source filter applied to the train split:

    arm A  official-only        705 official MS-ASL train sequences
    arm B  official+auxiliary   896 sequences (705 official + 191 WLASL)

Both keep all 100 output labels. Arm A leaves 6 labels with no training example
at all; those 6 labels keep their output index and get a class weight of 0.0,
and are reported as untrained rather than dropped from the vocabulary.

Held identical by construction, not by retyping
------------------------------------------------
* The architecture, dropout, L2, optimiser, learning-rate schedule, class
  weighting, batch size, epoch cap, patience and selection metric are imported
  from `ml_pipeline/training/experiment1/train_baseline.py`, so both arms run the
  same functions: the same `build`, the same `class_weights`, the same `ValF1`
  checkpoint selector, the same `save_checkpoint`.
* The recipe is read from experiment 1's saved `training_config.json` and is
  asserted equal to the recipe that run read from the prior selected config, so
  the arms cannot drift from the reference either.
* Seeding is exactly experiment 1's: `random.seed`, `np.random.seed` and
  `tf.random.set_seed` per seed, with the same seed list for both arms. Keras's
  `SeedGenerator` draws from the Python `random` module, so omitting any of
  these leaks process entropy into dropout -- experiment 2 found that the hard
  way.
* Preprocessing is the same call inside the loader
  (`normalize_sequence` then `pad_sequence(30)`), and the loader is the same
  experiment 1 `source_selection` module that already refuses auxiliary data for
  any split other than train.

Boundaries
----------
* The test split is never loaded. This script has no code path that reaches it,
  and it records the loader audit log so that claim is checkable.
* Validation is official-only and is the sole selection signal.
* Nothing under `ml_pipeline/datasets/` is written, moved or relinked.
* Experiment 1 and experiment 2 trees are not touched: output goes only to
  `ml_pipeline/models/exp_100_official_aux/`.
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
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from tensorflow.keras import callbacks, models  # noqa: E402

from app.ml.preprocessing import augment_sequence  # noqa: E402
from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment1.train_baseline import (  # noqa: E402
    Recipe, build, class_weights, file_sha256, recipe_from_prior)
from ml_pipeline.training.experiment1.train_baseline import (  # noqa: E402
    ValF1 as Experiment1ValF1)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_official_aux"
EXP1_CONFIG = (ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
               / "training_config.json")

# Arm A is experiment 1's own configuration. Seed 123 is added to both arms,
# not to one, so the spread is estimated from three matched runs instead of two.
SEEDS = (42, 7, 123)

ARMS = {
    "arm_a_official_only": "official-only",
    "arm_b_official_plus_auxiliary": "official+auxiliary",
}

# Imported, aliased, so that the class used for checkpoint selection is provably
# experiment 1's class and not a re-implementation.
ValF1 = Experiment1ValF1


def rel(path):
    """Repo-relative path when possible, absolute otherwise."""
    p = Path(path)
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def recipe_from_experiment1():
    """Rebuild experiment 1's recipe from its saved config and check it.

    Experiment 2 read the saved config for the same reason. Here the rebuilt
    recipe is additionally compared field-by-field with what experiment 1 itself
    derived from the prior selected config, so a silent divergence fails the
    run instead of quietly changing both arms.
    """
    saved = json.loads(EXP1_CONFIG.read_text(encoding="utf-8"))["recipe"]
    rebuilt = Recipe(**{k: saved[k] for k in Recipe.__annotations__})
    original = recipe_from_prior()
    drift = {k: (getattr(rebuilt, k), getattr(original, k))
             for k in Recipe.__annotations__
             if getattr(rebuilt, k) != getattr(original, k)}
    if drift:
        raise SystemExit(
            f"experiment 1's saved recipe no longer matches the recipe it was "
            f"built from; refusing to run a comparison against a moving "
            f"reference: {drift}")
    return rebuilt


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--arms", nargs="*", default=sorted(ARMS),
                    choices=sorted(ARMS))
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="test-only override; not used for the reported run")
    args = ap.parse_args()

    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    recipe = recipe_from_experiment1()
    if args.max_epochs:
        recipe.max_epochs = args.max_epochs
    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)
    val_counts = manifest["per_class_counts"]["val"]
    val_idxs = [labels.index(g) for g in labels if val_counts.get(g, 0) >= 1]

    ss.reset_audit()
    print("EXPERIMENT 3  official-only vs official+auxiliary", flush=True)
    print("Loading official validation once; the test split is never read by "
          "this script.", flush=True)
    Xva, yva, _, va_summary = ss.load_evaluation_arrays(data, "val", labels)

    # Load each arm's training set up front so both arms are known to be
    # resolvable, and to fail before any fitting rather than midway through it.
    train_sets = {}
    for arm in args.arms:
        mode = ARMS[arm]
        Xtr, ytr, kept, summary = ss.load_training_arrays(data, mode, labels,
                                                           manifest)
        checks = ss.cross_check_against_manifest(data, manifest, mode, labels,
                                                 kept, summary)
        if not checks["pass"]:
            raise SystemExit(
                f"{arm} ({mode}) source cross-check failed: {checks['failures']}")
        present = sorted({s.gloss for s in kept})
        if not all(labels[ytr[i]] == kept[i].gloss for i in range(len(ytr))):
            raise SystemExit(f"{arm}: a label index does not match its file's "
                             "gloss; refusing to train")
        train_sets[arm] = {
            "mode": mode, "X": Xtr, "y": ytr, "kept": kept,
            "summary": summary, "checks": checks,
            "present": present,
            "untrained": sorted(set(labels) - set(present)),
        }
        print(f"  {arm:<30} {Xtr.shape} {summary['by_source']}  "
              f"classes with data {len(present)}  untrained {len(train_sets[arm]['untrained'])}"
              f"  cross-check PASS", flush=True)

    arm_paths = {a: {s.relative_path for s in train_sets[a]["kept"]}
                 for a in train_sets}
    if not arm_paths[args.arms[0]] < arm_paths[args.arms[-1]]:
        print("  NOTE: arms are not a strict subset pair; run both to compare",
              flush=True)

    per_arm = {}
    for arm in args.arms:
        ts = train_sets[arm]
        weights = class_weights(recipe, ts["y"], n)
        rows = []
        for sd in args.seeds:
            random.seed(sd)
            np.random.seed(sd)
            tf.random.set_seed(sd)
            parts, ys = [ts["X"]], [ts["y"]]
            if recipe.jitter or recipe.mirror:
                a = augment_sequence(ts["X"], np.random.default_rng(seed=sd))
                k = ts["X"].shape[0]
                if recipe.jitter:
                    parts.append(a[k:2 * k])
                    ys.append(ts["y"])
                if recipe.mirror:
                    parts.append(a[2 * k:3 * k])
                    ys.append(ts["y"])
            X = np.concatenate(parts)
            y = np.concatenate(ys)
            ck = out / "checkpoints" / f"{ts['mode'].replace('+', '_')}_s{sd}.keras"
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
                "arm": arm, "source_mode": ts["mode"], "seed": sd,
                "best_epoch": cb.best_epoch, "epochs_run": len(cb.hist),
                "seconds": round(time.time() - t0, 1),
                "params": int(best.count_params()),
                "fit_samples": int(X.shape[0]),
                "train_samples": int(ts["X"].shape[0]),
                "val_accuracy_all_classes": round(float((pv == yva).mean()), 4),
                "val_macro_f1_measurable": round(float(f1_score(
                    yva, pv, labels=val_idxs, average="macro",
                    zero_division=0)), 4),
                "train_accuracy": round(float((pt == y).mean()), 4),
                "generalization_gap": round(
                    float((pt == y).mean()) - float((pv == yva).mean()), 4),
                "checkpoint": rel(ck),
                "checkpoint_sha256": file_sha256(ck),
                "checkpoint_bytes": ck.stat().st_size,
                "checkpoint_save_retries": len(cb.save_failures),
                "per_epoch": cb.hist,
            }
            rows.append(row)
            print(f"    {arm} seed {sd:<4} epochs {len(cb.hist):>3} best "
                  f"{str(cb.best_epoch):>4} valF1 {row['val_macro_f1_measurable']:.4f}"
                  f"  valAcc {row['val_accuracy_all_classes']:.4f}"
                  f"  train {row['train_accuracy']:.4f}"
                  f"  gap {row['generalization_gap']:+.4f}  ({row['seconds']}s)",
                  flush=True)
        f1 = [r["val_macro_f1_measurable"] for r in rows]
        acc = [r["val_accuracy_all_classes"] for r in rows]
        tr = [r["train_accuracy"] for r in rows]
        gp = [r["generalization_gap"] for r in rows]
        per_arm[arm] = {
            "source_mode": ts["mode"],
            "train_samples": int(ts["X"].shape[0]),
            "train_by_source": ts["summary"]["by_source"],
            "classes_with_train_examples": len(ts["present"]),
            "labels_with_zero_train_examples": ts["untrained"],
            "per_class_train_counts": ts["summary"]["per_class_counts"],
            "val_macro_f1_measurable_mean": round(float(np.mean(f1)), 4),
            "val_macro_f1_measurable_std": round(float(np.std(f1)), 4),
            "val_macro_f1_measurable_per_seed": f1,
            "val_accuracy_all_classes_mean": round(float(np.mean(acc)), 4),
            "val_accuracy_all_classes_std": round(float(np.std(acc)), 4),
            "train_accuracy_mean": round(float(np.mean(tr)), 4),
            "generalization_gap_mean": round(float(np.mean(gp)), 4),
            "parameter_count": rows[0]["params"],
            "per_seed": rows,
        }
        print(f"    {arm} mean valF1 {per_arm[arm]['val_macro_f1_measurable_mean']:.4f}"
              f" +/-{per_arm[arm]['val_macro_f1_measurable_std']:.4f}"
              f"   valAcc {per_arm[arm]['val_accuracy_all_classes_mean']:.4f}"
              f"   gap {per_arm[arm]['generalization_gap_mean']:+.4f}", flush=True)

    config = {
        "experiment": "experiment3_official_only_vs_official_plus_auxiliary",
        "arms": {a: ARMS[a] for a in args.arms},
        "design": ("matched pair: identical recipe, identical preprocessing, "
                   "identical seeds, identical selection metric; the source "
                   "filter on the train split is the only difference"),
        "recipe": asdict(recipe),
        "recipe_read_from": rel(EXP1_CONFIG),
        "recipe_matches_experiment_1_saved_recipe": True,
        "architecture_imported_from": (
            "ml_pipeline/training/experiment1/train_baseline.py"),
        "checkpoint_selector": (
            "experiment1.train_baseline.ValF1 -- validation macro-F1 over the "
            "classes that have a validation example"),
        "seeds": list(args.seeds),
        "seeds_identical_for_both_arms": True,
        "seed_controls": ["random.seed", "np.random.seed", "tf.random.set_seed"],
        "num_classes": n,
        "label_space": labels,
        "labels_dropped_from_vocabulary": [],
        "classes_in_selection_scope": len(val_idxs),
        "selection_metric": (
            "validation macro-F1 over the classes that have a validation "
            "example"),
        "selection_data": "official MS-ASL val only",
        "test_split_read": False,
        "test_used_for_checkpoint_selection": False,
        "test_used_for_hyperparameter_choices": False,
        "hyperparameters_tuned_in_this_experiment": False,
        "augmentation": {"jitter": recipe.jitter, "mirror": recipe.mirror,
                         "note": "recipe has both disabled, matching experiment 1"},
        "production_inference_changed": False,
        "dataset_files_modified": False,
        "prior_artifacts_overwritten": [],
        "checkpoints": {
            f"{arm}_s{r['seed']}": r["checkpoint"]
            for arm, d in per_arm.items() for r in d["per_seed"]},
    }
    (out / "training_config.json").write_text(json.dumps(config, indent=2),
                                              encoding="utf-8")

    # Strict nesting means: order the arms by how many files they select and
    # each one must be a strict subset of the next. Checking every ordered pair
    # instead would demand a < b and b < a at the same time and could never hold.
    ordered = sorted(arm_paths, key=lambda a: len(arm_paths[a]))
    source_rec = {
        "num_classes": n,
        "label_space": "manifest declared vocabulary; a label with no selected "
                       "sample keeps its output index and is reported as "
                       "untrained rather than removed",
        "dataset_files_modified": False,
        "note": ("file lists resolved on disk before loading; no dataset file "
                 "was created, moved, relinked or deleted by this run"),
        "arms": {
            arm: {
                "source_mode": ts["mode"],
                "summary": ts["summary"],
                "cross_check": ts["checks"],
                "selected_files": [s.relative_path for s in ts["kept"]],
                "labels_with_zero_train_examples": ts["untrained"],
            } for arm, ts in train_sets.items()},
        "arm_file_sets_are_strictly_nested": all(
            arm_paths[ordered[i]] < arm_paths[ordered[i + 1]]
            for i in range(len(ordered) - 1)),
        "arm_file_set_order_smallest_first": ordered,
        "splits_read_by_this_run": ss.audit_log(),
        "test_split_read": any(e["split"] == "test" for e in ss.audit_log()),
    }
    (out / "source_manifest.json").write_text(json.dumps(source_rec, indent=2),
                                              encoding="utf-8")

    metrics = {
        "experiment": "experiment3_official_only_vs_official_plus_auxiliary",
        "seeds": list(args.seeds),
        "arms": per_arm,
        "test_evaluated": False,
    }
    (out / "validation_metrics.json").write_text(json.dumps(metrics, indent=2),
                                                 encoding="utf-8")

    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "source_mode", "seed", "epoch", "train_loss",
                    "train_accuracy", "val_loss", "val_accuracy_all",
                    "val_macro_f1_measurable", "is_selected_checkpoint"])
        for arm, d in per_arm.items():
            for r in d["per_seed"]:
                for e in r["per_epoch"]:
                    w.writerow([arm, r["source_mode"], r["seed"], e["epoch"],
                                e["train_loss"], e["train_accuracy"],
                                e["val_loss"], e["val_accuracy_all"],
                                e["val_macro_f1_measurable"],
                                int(e["epoch"] == r["best_epoch"])])

    for arm, d in per_arm.items():
        primary = d["per_seed"][0]
        shutil.copy2(out / "checkpoints" /
                     Path(primary["checkpoint"]).name,
                     out / f"word_model_{arm}.keras")
    (out / "word_labels.json").write_text(json.dumps(labels, indent=2),
                                          encoding="utf-8")

    print("\nsaved training_config.json, source_manifest.json, "
          "validation_metrics.json, curves.csv and per-arm checkpoints to "
          f"{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())