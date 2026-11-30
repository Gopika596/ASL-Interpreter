#!/usr/bin/env python
"""Experiment 5: the isolated augmented training run.

Two arms, two seeds each, four runs total:

* ``baseline``  - the 705 frozen official training arrays, unchanged
* ``augmented`` - the same 705 plus the 35 Experiment 5 staged arrays

Both arms run through **this** module, so they differ by exactly the 35 added
samples and by nothing else: same code, same seeds, same data order, same
selection rule.

Nothing here is reimplemented. ``Recipe``, ``recipe_from_prior``, ``build``,
``class_weights``, ``ValF1``, ``save_checkpoint`` and ``file_sha256`` are all
imported from ``experiment1.train_baseline``; ``load_split`` and the label
constants come from ``experiment1.source_selection``; ``normalize_sequence`` and
``pad_sequence`` come from ``app.ml.preprocessing``. A copy could drift from the
baseline; an import cannot.

The training arrays are materialised by
``prepare_training_manifest.load_manifest_arrays``, which resolves paths from the
approved manifest so the staged arrays - which live outside the dataset tree and
are unreachable by the production loader - can be included without editing
production code or writing into a hardlinked directory.

Validation is loaded through the production loader, unchanged and untouched. The
test split is never requested: the only loader call takes ``"val"``.

Every run is appended to the experiment log, including failures and discards.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment1 import train_baseline as tb  # noqa: E402
from ml_pipeline.training.experiment5 import execution_mode as em  # noqa: E402
from ml_pipeline.training.experiment5.prepare_training_manifest import (  # noqa: E402
    MANIFEST_JSON, load_manifest_arrays, rel)

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_augmented"
RUN_LOG = OUT / "experiment_log.jsonl"
SEEDS = (42, 7)
ARMS = ("baseline", "augmented")


def append_log(record: dict, out: Path) -> None:
    """Append one run record. Failures and discards are logged, never dropped.

    The destination is the **run's own** output directory. Binding it to the
    module-level ``RUN_LOG`` meant a run invoked with ``--out`` appended its
    records into whichever experiment owned that path - Experiment 6B's four
    runs landed in Experiment 5's log until this was fixed.
    """
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "experiment_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def load_validation(labels: list):
    """Official validation, unchanged. The test split is never requested."""
    Xva, yva, _, summary = ss.load_evaluation_arrays(DATA, "val", labels)
    return Xva, yva, summary


def train_one(arm: str, seed: int, Xtr, ytr, Xva, yva, val_idxs, n, recipe,
              labels: list, out: Path) -> dict:
    """One (arm, seed) run. Mirrors experiment1's loop step for step."""
    import tensorflow as tf
    from tensorflow.keras import callbacks, models
    from sklearn.metrics import f1_score

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    weights = tb.class_weights(recipe, ytr, n)
    ck = out / "checkpoints" / f"{arm}_s{seed}.keras"
    ck.parent.mkdir(parents=True, exist_ok=True)

    X, y = Xtr, ytr
    model = tb.build(recipe, n)
    cb = tb.ValF1(Xva, yva, str(ck), val_idxs, recipe.patience)
    started = time.time()
    model.fit(X, y, validation_data=(Xva, yva), epochs=recipe.max_epochs,
              batch_size=recipe.batch_size, class_weight=weights,
              callbacks=[cb, callbacks.ReduceLROnPlateau(
                  monitor="val_loss", mode="min", factor=0.5, patience=3,
                  min_lr=1e-5, verbose=0)],
              verbose=0, shuffle=True)

    best = models.load_model(ck)
    pv = best.predict(Xva, batch_size=512, verbose=0).argmax(1)
    pt = best.predict(X, batch_size=512, verbose=0).argmax(1)

    per_class = {}
    for gi, g in enumerate(labels):
        support = int((yva == gi).sum())
        tp = int(((pv == gi) & (yva == gi)).sum())
        fp = int(((pv == gi) & (yva != gi)).sum())
        fn = int(((pv != gi) & (yva == gi)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[g] = {"f1": round(f1, 6), "precision": round(prec, 6),
                        "recall": round(rec, 6), "support": support,
                        "predicted": int((pv == gi).sum())}

    never = sorted(g for g, v in per_class.items()
                   if v["support"] > 0 and v["predicted"] == 0)
    row = {
        "arm": arm,
        "seed": seed,
        "status": "completed",
        "train_samples": int(X.shape[0]),
        "best_epoch": cb.best_epoch,
        "epochs_run": len(cb.hist),
        "seconds": round(time.time() - started, 1),
        "params": int(best.count_params()),
        "fit_samples": int(X.shape[0]),
        "val_accuracy_all_classes": round(float((pv == yva).mean()), 4),
        "val_macro_f1_measurable": round(float(f1_score(
            yva, pv, labels=val_idxs, average="macro", zero_division=0)), 4),
        "val_macro_f1_all_labels": round(float(f1_score(
            yva, pv, average="macro", zero_division=0)), 4),
        "val_weighted_f1_all_labels": round(float(f1_score(
            yva, pv, average="weighted", zero_division=0)), 4),
        "train_accuracy": round(float((pt == y).mean()), 4),
        "generalization_gap": round(
            float((pt == y).mean()) - float((pv == yva).mean()), 4),
        "classes_with_val_support": len(val_idxs),
        "classes_with_nonzero_f1": sum(
            1 for v in per_class.values() if v["f1"] > 0),
        "classes_never_predicted": never,
        "classes_never_predicted_count": len(never),
        "water": per_class.get("WATER"),
        "who": per_class.get("WHO"),
        "checkpoint": rel(ck),
        "checkpoint_sha256": tb.file_sha256(ck),
        "checkpoint_bytes": ck.stat().st_size,
        "checkpoint_save_retries": len(cb.save_failures),
        "per_class_val": per_class,
        "per_epoch": cb.hist,
    }
    print(f"  {arm:<9} seed {seed:<3} valF1(scope)={row['val_macro_f1_measurable']:.4f}"
          f"  valF1(all)={row['val_macro_f1_all_labels']:.4f}"
          f"  valAcc={row['val_accuracy_all_classes']:.4f}"
          f"  gap={row['generalization_gap']:+.4f}  ({row['seconds']}s)", flush=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    em.add_execute_arguments(ap, "train both arms on both seeds")
    ap.add_argument("--manifest", type=Path, default=MANIFEST_JSON)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    args = ap.parse_args()
    execute, _ = em.resolve_execute(sys.argv[1:])

    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    out = args.out.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    labels = list(manifest["classes"])
    n = len(labels)
    recipe = tb.recipe_from_prior()

    print("EXPERIMENT 5  augmented training run", flush=True)
    print(f"  manifest {rel(args.manifest)}", flush=True)
    print(f"  output   {rel(out)}", flush=True)
    print(f"  seeds    {args.seeds} | arms {ARMS}", flush=True)
    print(f"  MODE     {'EXECUTE' if execute else 'DRY RUN'}", flush=True)
    if not execute:
        print("\nDRY RUN COMPLETE - nothing trained or written")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)

    Xva, yva, va_summary = load_validation(labels)
    manifest_val = json.loads((DATA / "manifest.json").read_text(
        encoding="utf-8"))["per_class_counts"]["val"]
    val_idxs = [labels.index(g) for g in labels if manifest_val.get(g, 0) >= 1]
    print(f"  val {Xva.shape} official-only, selection scope "
          f"{len(val_idxs)} classes", flush=True)

    results = {"baseline": [], "augmented": []}
    for arm in ARMS:
        print(f"\nARM {arm}", flush=True)
        if arm == "baseline":
            sub = dict(manifest)
            sub = {**manifest, "samples": {**manifest["samples"],
                                           "added": []}}
        loaded = load_manifest_arrays(sub if arm == "baseline" else manifest,
                                      labels)
        Xtr, ytr = loaded["X"], loaded["y"]
        print(f"  train {Xtr.shape} ({len(loaded['kept'])} samples, "
              f"{len(loaded['rejected_short'])} rejected short)", flush=True)
        for seed in args.seeds:
            rec = {"arm": arm, "seed": seed, "started": time.time()}
            try:
                row = train_one(arm, seed, Xtr, ytr, Xva, yva, val_idxs, n,
                                recipe, labels, out)
                rec.update(row)
            except Exception as exc:                       # noqa: BLE001
                rec.update(status="failed",
                           error=f"{type(exc).__name__}: {exc}")
                print(f"  {arm:<9} seed {seed:<3} FAILED: "
                      f"{type(exc).__name__}: {exc}", flush=True)
            append_log(rec, out)
            results[arm].append(rec)

    completed = {a: [r for r in rows if r["status"] == "completed"]
                 for a, rows in results.items()}
    failed = {a: [r for r in rows if r["status"] != "completed"]
              for a, rows in results.items()}
    summary = {
        "experiment": "experiment5_augmented_training",
        "output_dir": rel(out),
        "manifest": rel(args.manifest),
        "seeds": args.seeds,
        "arms": list(ARMS),
        "recipe": {k: getattr(recipe, k) for k in recipe.__annotations__},
        "num_classes": n,
        "selection_scope_classes": len(val_idxs),
        "validation": {"samples": int(Xva.shape[0]),
                       "by_source": va_summary["by_source"]},
        "per_arm": completed,
        "failed_runs": {a: [{"seed": r["seed"], "error": r.get("error")}
                            for r in rows] for a, rows in failed.items()},
        "all_runs_completed": all(len(v) == len(args.seeds)
                                   for v in completed.values()),
        "test_split_read": False,
        "dataset_files_written": 0,
        "baseline_modified": False,
    }
    (out / "training_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    print("\nARM SUMMARY (mean over seeds)")
    for arm in ARMS:
        rows = completed[arm]
        if not rows:
            print(f"  {arm:<9} no completed runs")
            continue
        f1 = [r["val_macro_f1_measurable"] for r in rows]
        acc = [r["val_accuracy_all_classes"] for r in rows]
        print(f"  {arm:<9} scopeF1={np.mean(f1):.4f}"
              f" (sd {np.std(f1):.4f})  valAcc={np.mean(acc):.4f}"
              f"  n={rows[0]['train_samples']}")
    print(f"\nall runs completed: {summary['all_runs_completed']}")
    print(f"log: {rel(RUN_LOG)}")
    print(f"results: {rel(out / 'training_results.json')}")
    return 0 if summary["all_runs_completed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())