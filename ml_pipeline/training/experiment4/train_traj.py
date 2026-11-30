#!/usr/bin/env python
"""Experiment 4A: wrist-trajectory feature representation, three matched arms.

    arm A0  63 baseline features                    (matched baseline)
    arm A1  63 + 6-dim clip-relative wrist trajectory   (treatment)
    arm A2  63 + 6-dim deterministic label-blind placebo (parameter-matched control)

All three arms run in one process, through one code path, from **one** resolved
file list, with one recipe object and one seed list. The only thing that differs
is the width of the input and the content of the last six channels.

Held identical by construction, not by retyping
------------------------------------------------
* The recipe is read from experiment 1's saved ``training_config.json`` and is
  asserted equal to the recipe that run read from the prior selected config, so
  these arms cannot drift from the reference.
* ``Recipe``, ``recipe_from_prior``, ``class_weights``, ``ValF1``,
  ``save_checkpoint`` and ``file_sha256`` are **imported** from
  ``experiment1.train_baseline`` rather than copied, so the class-weighting
  policy, the checkpoint-selection procedure and the Windows-safe save are the
  same code objects.
* ``build_model`` is the one function that could not be imported, because
  experiment 1's ``build`` hard-codes ``input_shape=(T, 63)``. It is a
  parameterised transcription of that function and a unit test asserts that at
  width 63 it produces the same layer types, the same per-layer configuration
  and the same parameter count as ``experiment1.train_baseline.build``.
* Seeding is exactly experiment 1's: ``random.seed``, ``np.random.seed`` and
  ``tf.random.set_seed`` per seed, same seed list for all arms.
* The 63 base features come from the same ``normalize_sequence`` call in all
  arms and are concatenated before the block, so they are byte-identical.

Fairness of the file lists
--------------------------
``matched_selection.resolve_matched_files`` is called once for train and once
for val, and the resulting ``MatchedSelection`` object is passed to every arm.
The 25 pre-normalized files (24 ``nurse_*`` train + 1 val) are excluded from
**all three arms**, so NURSE has zero official-only training examples in every
arm. NURSE keeps its output index; it is simply untrained, and
``class_weights`` gives it 0.0. See ``matched_selection`` for why zero-filling
was rejected.

Predeclared selection criterion (fixed before any training ran)
--------------------------------------------------------------
PRIMARY: mean over seeds {42, 7} of validation macro-F1 on the **trainable
scope** — the classes with at least one training sample and at least one
validation sample. This scope is identical for all three arms because they share
one file list, and it cannot score a label the exclusion left untrained.

GATE: A1 passes only if its PRIMARY mean is strictly greater than A0's *and*
strictly greater than A2's. Beating the historical experiment-1 baseline is
reported but is explicitly not evidence, because that baseline was fitted on 705
files including the 24 NURSE files these arms exclude.

Boundaries
----------
* The test split is never loaded. There is no code path to it in this package,
  and the loader audit log is written to disk so the claim is checkable.
* Validation is official-only and is the sole selection signal.
* Nothing under ``ml_pipeline/datasets/`` is written, moved or relinked.
* Experiments 1-3 trees, the frozen experiment-1 baseline, ``app/`` and the
  production model are not touched. Output goes only to
  ``ml_pipeline/models/exp_100_trajectory/``.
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

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import callbacks, layers, models  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment1.train_baseline import (  # noqa: E402
    PRIOR_CONFIG,
    Recipe,
    ValF1,
    class_weights,
    file_sha256,
    recipe_from_prior,
    save_checkpoint,
)
from ml_pipeline.training.experiment4 import matched_selection as ms  # noqa: E402
from ml_pipeline.training.experiment4 import trajectory_features as tf4  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_trajectory"
HISTORICAL = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
T, SEEDS = ss.MAX_LEN, (42, 7)
SOURCE_MODE = "official-only"

PREDECLARED_CRITERION = {
    "primary_metric": "validation macro-F1 on the trainable scope",
    "trainable_scope_definition": (
        "classes with >=1 official-only training sample AND >=1 validation "
        "sample, under the single matched file list shared by all three arms"),
    "aggregation": "mean over seeds [42, 7]",
    "gate_rule": (
        "A1 passes only if PRIMARY(A1) > PRIMARY(A0) AND PRIMARY(A1) > "
        "PRIMARY(A2). Beating the historical experiment-1 baseline is reported "
        "but is NOT evidence, because that baseline was fitted on 705 files "
        "including the 24 NURSE files every arm here excludes."),
    "secondary_reported_not_gating": [
        "per-seed win/loss of A1 against A0 and A2",
        "margin compared against the observed seed spread",
        "classes never predicted on validation",
    ],
}


def rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def build_model(recipe: Recipe, n: int, feature_dim: int):
    """Parameterised transcription of ``experiment1.train_baseline.build``.

    Identical in every respect except that the input width is an argument, which
    is what lets arm A0 stay at 63 while A1 and A2 reach 69. A unit test pins
    the equivalence at width 63.
    """
    rk = tf.keras.regularizers.l2(recipe.l2_kernel) if recipe.l2_kernel > 0 else None
    rr = (tf.keras.regularizers.l2(recipe.l2_recurrent)
          if recipe.l2_recurrent > 0 else None)
    blocks = [layers.Masking(mask_value=0.0, input_shape=(T, feature_dim))]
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


def per_class_table(y, pred, labels, scope):
    """Per-class precision/recall/F1/support on validation, for every label."""
    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=list(range(len(labels))), zero_division=0)
    rows = []
    for i, gloss in enumerate(labels):
        rows.append({
            "label_index": i,
            "gloss": gloss,
            "support": int(s[i]),
            "precision": round(float(p[i]), 6),
            "recall": round(float(r[i]), 6),
            "f1": round(float(f[i]), 6),
            "predicted_count": int((pred == i).sum()),
            "in_trainable_scope": gloss in scope,
        })
    return rows


def scope_macro_f1(y, pred, idxs):
    if not idxs:
        return 0.0
    return float(f1_score(y, pred, labels=idxs, average="macro", zero_division=0))


def evaluate_gate(all_metrics: dict) -> dict:
    """Apply the predeclared gate rule to the finished per-arm metrics.

    Pure, so it can be tested without training anything. The rule is the one
    fixed in :data:`PREDECLARED_CRITERION` before any run: A1 must beat **both**
    A0 and A2 on the PRIMARY mean. Beating the historical experiment-1 baseline
    is deliberately not part of the rule.
    """
    gate = {"criterion": PREDECLARED_CRITERION, "opened": False,
            "test_evaluated": False}
    if not all(all_metrics.get(a) for a in ("A0", "A1", "A2")):
        gate["next_action"] = ("INCOMPLETE. All three arms must produce metrics "
                               "before the gate can be evaluated.")
        return gate

    def primary(arm):
        return all_metrics[arm]["val_macro_f1_trainable_scope_mean"]

    def per_seed(arm):
        return [r["val_macro_f1_trainable_scope"]
                for r in all_metrics[arm]["per_seed"]]

    beats_a0 = primary("A1") > primary("A0")
    beats_a2 = primary("A1") > primary("A2")
    spread = max(all_metrics[a]["val_macro_f1_trainable_scope_std"]
                 for a in ("A0", "A1", "A2"))
    margin = min(primary("A1") - primary("A0"), primary("A1") - primary("A2"))
    gate.update({
        "primary": {a: primary(a) for a in ("A0", "A1", "A2")},
        "A1_beats_A0": bool(beats_a0),
        "A1_beats_A2": bool(beats_a2),
        "gate_passed": bool(beats_a0 and beats_a2),
        "largest_seed_std_across_arms": round(float(spread), 6),
        "margin_A1_minus_A0": round(primary("A1") - primary("A0"), 6),
        "margin_A1_minus_A2": round(primary("A1") - primary("A2"), 6),
        "margin_exceeds_seed_spread": bool(margin > spread),
        "per_seed_consistency": {
            "A1_beats_A0_per_seed": [a > b for a, b
                                     in zip(per_seed("A1"), per_seed("A0"))],
            "A1_beats_A2_per_seed": [a > b for a, b
                                     in zip(per_seed("A1"), per_seed("A2"))],
        },
        "next_action": ("STOP. Report the gate result and await explicit "
                        "authorisation before any test evaluation."
                        if beats_a0 and beats_a2 else
                        "STOP. Gate not passed; do not open test."),
    })
    return gate


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--arms", nargs="*", default=list(tf4.ARMS))
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    ap.add_argument("--max-epochs", type=int, default=None)
    args = ap.parse_args()

    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "arms").mkdir(exist_ok=True)

    recipe = recipe_from_prior()
    if args.max_epochs:
        recipe.max_epochs = args.max_epochs
    reference = json.loads(
        (HISTORICAL / "training_config.json").read_text(encoding="utf-8"))["recipe"]
    drift = [k for k in Recipe.__annotations__ if asdict(recipe)[k] != reference[k]]
    if drift:
        raise SystemExit(f"recipe drifted from the reference on {drift}")

    ss.reset_audit()
    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)
    if n != 100:
        raise SystemExit(f"expected a 100-class label space, got {n}")
    if "NURSE" not in labels:
        raise SystemExit("NURSE is missing from the declared label space")

    print("EXPERIMENT 4A  wrist-trajectory representation", flush=True)
    print(f"arms={args.arms}  seeds={args.seeds}  labels={n}", flush=True)

    # ---- one file list, shared by every arm ------------------------------- #
    train_sel = ms.load_matched_training(data, labels, SOURCE_MODE)
    val_sel = ms.load_matched_validation(data, labels, SOURCE_MODE)
    train_sum = ms.summarise(train_sel, labels)
    val_sum = ms.summarise(val_sel, labels)

    scope_glosses = ms.trainable_scope(train_sum["per_class_counts"],
                                       val_sum["per_class_counts"])
    measurable = ms.measurable_scope(val_sum["per_class_counts"], labels)
    scope_idxs = [labels.index(g) for g in scope_glosses]
    measurable_idxs = [labels.index(g) for g in measurable]

    train_counts = train_sum["per_class_counts"]
    val_counts = val_sum["per_class_counts"]
    untrained = sorted(set(labels) - set(train_counts))
    untrained_measurable = sorted(set(measurable) & set(untrained))
    nurse_idx = labels.index("NURSE")

    print(f"  train files {train_sum['raw_landmark_files_kept']} "
          f"(+{train_sum['prenormalized_files_excluded']} pre-normalized excluded)",
          flush=True)
    print(f"  val   files {val_sum['raw_landmark_files_kept']} "
          f"(+{val_sum['prenormalized_files_excluded']} pre-normalized excluded)",
          flush=True)
    print(f"  trainable scope {len(scope_glosses)} classes | measurable "
          f"{len(measurable)} | untrained labels {len(untrained)}", flush=True)
    print(f"  NURSE (index {nurse_idx}): train={train_counts.get('NURSE', 0)} "
          f"val={val_counts.get('NURSE', 0)} -> output index retained, "
          f"class weight 0.0, excluded from the trainable scope", flush=True)

    # ---- placebo calibration from the TRAIN split only, before any array --- #
    # It is fitted on the real trajectory blocks of the training files, needs no
    # label, and reads no validation or test array.
    train_blocks = np.stack([
        tf4.wrist_trajectory_block(np.load(data / s.relative_path))
        for s in train_sel.samples])
    calibration = tf4.compute_placebo_calibration(train_blocks)
    (out / "placebo_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8")
    print(f"  placebo calibration from {calibration['n_train_blocks']} train "
          f"blocks (label-free, no val/test read)", flush=True)

    # ---- build arrays once per arm, from the one shared file list ---------- #
    ss.reset_audit()
    arrays = {}
    for arm in args.arms:
        Xtr, ytr, ktr, _ = ms.build_arm_arrays(data, train_sel, labels, arm,
                                               calibration=calibration)
        Xva, yva, kva, _ = ms.build_arm_arrays(data, val_sel, labels, arm,
                                               calibration=calibration)
        arrays[arm] = {"Xtr": Xtr, "ytr": ytr, "ktr": ktr,
                       "Xva": Xva, "yva": yva, "kva": kva}
        print(f"  arm {arm}: train {Xtr.shape}  val {Xva.shape}", flush=True)

    ytr = arrays[args.arms[0]]["ytr"]
    for arm in args.arms[1:]:
        if not np.array_equal(arrays[arm]["ytr"], ytr):
            raise SystemExit(f"arm {arm} label vector differs from arm {args.arms[0]}")
    weights = class_weights(recipe, ytr, n)
    print(f"  class weights: {len(weights)} labels, "
          f"{int((np.array(list(weights.values())) == 0).sum())} at 0.0", flush=True)

    # ---- selection record ------------------------------------------------- #
    (out / "matched_selection.json").write_text(json.dumps({
        "source_mode": SOURCE_MODE,
        "shared_by_all_arms": True,
        "train": train_sum, "val": val_sum,
        "trainable_scope": scope_glosses,
        "measurable_scope": measurable,
        "untrained_labels": untrained,
        "untrained_but_measurable_labels": untrained_measurable,
        "nurse": {
            "label_index": nurse_idx,
            "train_samples_after_exclusion": train_counts.get("NURSE", 0),
            "val_samples_after_exclusion": val_counts.get("NURSE", 0),
            "in_trainable_scope": "NURSE" in scope_glosses,
            "output_index_retained": True,
            "class_weight": float(weights.get(nurse_idx, 0.0)),
            "interpretation": (
                "NURSE has ZERO official-only training examples after the "
                "documented pre-normalized exclusion. Any NURSE score is an "
                "untrained-label artefact and must not be read as learned "
                "recognition."),
        },
        "exclusion": {
            "rule": "stored (T, 63) already-normalized arrays are dropped",
            "train_excluded": train_sum["prenormalized_excluded_paths"],
            "val_excluded": val_sum["prenormalized_excluded_paths"],
            "total_files_excluded": (train_sum["prenormalized_files_excluded"]
                                     + val_sum["prenormalized_files_excluded"]),
            "why_not_zero_filled": (
                "an all-zero block is a perfect 'therefore NURSE' signature, "
                "and NURSE is measurable, so the treatment would be scored on a "
                "signature the control invented"),
        },
        "loader_audit_log": ss.audit_log(),
        "test_split_read": any(e["split"] == "test" for e in ss.audit_log()),
    }, indent=2), encoding="utf-8")

    (out / "predeclared_criterion.json").write_text(
        json.dumps(PREDECLARED_CRITERION, indent=2), encoding="utf-8")

    # ---- train ------------------------------------------------------------ #
    all_metrics = {}
    for arm in args.arms:
        arm_dir = out / "arms" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "checkpoints").mkdir(exist_ok=True)
        Xtr, Xva = arrays[arm]["Xtr"], arrays[arm]["Xva"]
        width = Xtr.shape[2]
        per_seed = []
        for sd in args.seeds:
            random.seed(sd)
            np.random.seed(sd)
            tf.random.set_seed(sd)
            ck = arm_dir / "checkpoints" / f"{arm}_s{sd}.keras"
            model = build_model(recipe, n, width)
            cb = ValF1(Xva, arrays[arm]["yva"], str(ck), scope_idxs, recipe.patience)
            t0 = time.time()
            model.fit(Xtr, ytr, validation_data=(Xva, arrays[arm]["yva"]),
                      epochs=recipe.max_epochs, batch_size=recipe.batch_size,
                      class_weight=weights,
                      callbacks=[cb, callbacks.ReduceLROnPlateau(
                          monitor="val_loss", mode="min", factor=0.5, patience=3,
                          min_lr=1e-5, verbose=0)],
                      verbose=0, shuffle=True)
            best = models.load_model(ck)
            pv = best.predict(Xva, batch_size=512, verbose=0).argmax(1)
            pt = best.predict(Xtr, batch_size=512, verbose=0).argmax(1)
            yva = arrays[arm]["yva"]
            scope_mask = np.isin(yva, scope_idxs)
            never = sorted(labels[i] for i in range(n) if not (pv == i).any())
            row = {
                "seed": sd,
                "best_epoch": cb.best_epoch,
                "epochs_run": len(cb.hist),
                "seconds": round(time.time() - t0, 1),
                "params": int(best.count_params()),
                "input_width": int(width),
                "fit_samples": int(Xtr.shape[0]),
                "val_accuracy_all_classes": round(float((pv == yva).mean()), 6),
                "val_macro_f1_trainable_scope": round(
                    scope_macro_f1(yva, pv, scope_idxs), 6),
                "val_macro_f1_measurable_scope": round(
                    scope_macro_f1(yva, pv, measurable_idxs), 6),
                "val_accuracy_trainable_scope": round(
                    float((pv[scope_mask] == yva[scope_mask]).mean()), 6),
                "train_accuracy": round(float((pt == ytr).mean()), 6),
                "generalization_gap": round(
                    float((pt == ytr).mean()) - float((pv == yva).mean()), 6),
                "classes_never_predicted_val": len(never),
                "classes_never_predicted_val_list": never,
                "masked_timesteps": int(np.all(Xtr == 0.0, axis=-1).sum()),
                "checkpoint_sha256": file_sha256(ck),
                "checkpoint_bytes": ck.stat().st_size,
                "checkpoint_save_retries": len(cb.save_failures),
                "per_class_val": per_class_table(yva, pv, labels, scope_glosses),
                "per_epoch": cb.hist,
            }
            per_seed.append(row)
            print(f"  {arm} seed {sd:<3} valF1(trainable)="
                  f"{row['val_macro_f1_trainable_scope']:.4f}  "
                  f"valF1(measurable)={row['val_macro_f1_measurable_scope']:.4f}  "
                  f"valAcc(all)={row['val_accuracy_all_classes']:.4f}  "
                  f"gap={row['generalization_gap']:+.4f}  "
                  f"neverPredicted={len(never)}  params={row['params']}  "
                  f"({row['seconds']}s)", flush=True)

        primary = [r["val_macro_f1_trainable_scope"] for r in per_seed]
        metrics = {
            "arm": arm,
            "arm_description": tf4.ARM_DESCRIPTION[arm],
            "input_width": int(Xtr.shape[2]),
            "block_names": list(tf4.BLOCK_NAMES) if arm != "A0" else [],
            "train_samples": int(Xtr.shape[0]),
            "val_samples": int(Xva.shape[0]),
            "trainable_scope_classes": len(scope_idxs),
            "measurable_scope_classes": len(measurable_idxs),
            "per_seed": per_seed,
            "val_macro_f1_trainable_scope_mean": round(float(np.mean(primary)), 6),
            "val_macro_f1_trainable_scope_std": round(float(np.std(primary)), 6),
            "val_macro_f1_measurable_scope_mean": round(float(np.mean(
                [r["val_macro_f1_measurable_scope"] for r in per_seed])), 6),
            "val_accuracy_all_classes_mean": round(float(np.mean(
                [r["val_accuracy_all_classes"] for r in per_seed])), 6),
            "val_accuracy_all_classes_std": round(float(np.std(
                [r["val_accuracy_all_classes"] for r in per_seed])), 6),
            "train_accuracy_mean": round(float(np.mean(
                [r["train_accuracy"] for r in per_seed])), 6),
            "generalization_gap_mean": round(float(np.mean(
                [r["generalization_gap"] for r in per_seed])), 6),
            "classes_never_predicted_val_mean": round(float(np.mean(
                [r["classes_never_predicted_val"] for r in per_seed])), 2),
            "params": per_seed[0]["params"],
            "seeds": list(args.seeds),
            "test_evaluated": False,
            "nurse_val": {
                "gloss": "NURSE",
                "train_samples": train_counts.get("NURSE", 0),
                "val_samples": val_counts.get("NURSE", 0),
                "per_seed_f1": [next(c["f1"] for c in r["per_class_val"]
                                     if c["gloss"] == "NURSE")
                                for r in per_seed],
                "interpretation": "untrained label; not evidence of recognition",
            },
        }
        (arm_dir / "validation_metrics.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8")
        (arm_dir / "training_config.json").write_text(json.dumps({
            "experiment": "experiment4a_wrist_trajectory",
            "arm": arm,
            "arm_description": tf4.ARM_DESCRIPTION[arm],
            "input_width": int(Xtr.shape[2]),
            "recipe": asdict(recipe),
            "recipe_source": rel(HISTORICAL / "training_config.json"),
            "recipe_unchanged_from_experiment1": True,
            "seeds": list(args.seeds),
            "num_classes": n,
            "classes_with_training_examples": len(train_counts),
            "labels_with_zero_training_examples": untrained,
            "selection_metric": PREDECLARED_CRITERION["primary_metric"],
            "trainable_scope_classes": len(scope_idxs),
            "selection_data": "official MS-ASL val only",
            "test_read_during_training": False,
            "production_inference_changed": False,
            "dataset_files_modified": False,
            "augmentation_applied": bool(recipe.jitter or recipe.mirror),
        }, indent=2), encoding="utf-8")
        (arm_dir / "word_labels.json").write_text(
            json.dumps(labels, indent=2), encoding="utf-8")

        with open(arm_dir / "curves.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["arm", "seed", "epoch", "train_loss", "train_accuracy",
                        "val_loss", "val_accuracy_all",
                        "val_macro_f1_trainable_scope",
                        "is_selected_checkpoint"])
            for r in per_seed:
                for e in r["per_epoch"]:
                    w.writerow([arm, r["seed"], e["epoch"], e["train_loss"],
                                e["train_accuracy"], e["val_loss"],
                                e["val_accuracy_all"], e["val_macro_f1_measurable"],
                                int(e["epoch"] == r["best_epoch"])])

        shutil.copy2(arm_dir / "checkpoints" / f"{arm}_s{per_seed[0]['seed']}.keras",
                     arm_dir / "word_model.keras")
        (arm_dir / "frozen_candidate.json").write_text(json.dumps({
            "frozen": True,
            "arm": arm,
            "selection_complete": True,
            "selected_on": PREDECLARED_CRITERION["primary_metric"],
            "hyperparameters_tuned": False,
            "test_seen_during_selection": False,
            "test_evaluation_authorised": False,
            "test_split": "closed; opening it requires the predeclared gate to "
                          "pass AND explicit human authorisation",
            "label_space": labels,
            "model": rel(arm_dir / "word_model.keras"),
        }, indent=2), encoding="utf-8")
        all_metrics[arm] = metrics

    # ---- comparison ------------------------------------------------------- #
    historical = {}
    hist_val = HISTORICAL / "validation_metrics.json"
    if hist_val.is_file():
        h = json.loads(hist_val.read_text(encoding="utf-8"))
        historical = {
            "source": rel(HISTORICAL),
            "train_samples": h.get("train_samples"),
            "val_samples": h.get("val_samples"),
            "val_macro_f1_measurable_mean": h.get("val_macro_f1_measurable_mean"),
            "val_macro_f1_measurable_std": h.get("val_macro_f1_measurable_std"),
            "val_accuracy_all_classes_mean": h.get("val_accuracy_all_classes_mean"),
            "train_accuracy_mean": h.get("train_accuracy_mean"),
            "generalization_gap_mean": h.get("generalization_gap_mean"),
            "is_matched": False,
            "why_not_matched": (
                "fitted on 705 train and 226 val files, i.e. it INCLUDES the 24 "
                "nurse_* and 1 val pre-normalized files every arm here excludes, "
                "and it reports a 69-class measurable scope rather than this "
                "experiment's trainable scope. It is a historical reference, not "
                "a control."),
        }

    gate = evaluate_gate(all_metrics)
    (out / "test_gate.json").write_text(json.dumps(gate, indent=2),
                                         encoding="utf-8")

    (out / "comparison.json").write_text(json.dumps({
        "experiment": "experiment4a_wrist_trajectory",
        "arms": {a: {
            "input_width": all_metrics[a]["input_width"],
            "description": tf4.ARM_DESCRIPTION[a],
            "params": all_metrics[a]["params"],
            "train_samples": all_metrics[a]["train_samples"],
            "val_macro_f1_trainable_scope_mean":
                all_metrics[a]["val_macro_f1_trainable_scope_mean"],
            "val_macro_f1_trainable_scope_std":
                all_metrics[a]["val_macro_f1_trainable_scope_std"],
            "val_macro_f1_measurable_scope_mean":
                all_metrics[a]["val_macro_f1_measurable_scope_mean"],
            "val_accuracy_all_classes_mean":
                all_metrics[a]["val_accuracy_all_classes_mean"],
            "train_accuracy_mean": all_metrics[a]["train_accuracy_mean"],
            "generalization_gap_mean": all_metrics[a]["generalization_gap_mean"],
            "classes_never_predicted_val_mean":
                all_metrics[a]["classes_never_predicted_val_mean"],
        } for a in all_metrics},
        "historical_reference_not_a_control": historical,
        "predeclared_criterion": PREDECLARED_CRITERION,
        "gate": gate,
        "label_space_size": n,
        "test_split_read": any(e["split"] == "test" for e in ss.audit_log()),
        "loader_audit_log": ss.audit_log(),
        "dataset_files_modified": False,
        "production_inference_changed": False,
    }, indent=2), encoding="utf-8")

    print("\n=== Experiment 4A validation summary (test NOT touched) ===")
    print(f"{'arm':<5}{'width':>7}{'params':>9}{'valF1(scope)':>14}"
          f"{'+-':>9}{'valAcc(all)':>13}{'trainAcc':>10}{'gap':>9}{'never':>7}")
    for a in all_metrics:
        m = all_metrics[a]
        print(f"{a:<5}{m['input_width']:>7}{m['params']:>9}"
              f"{m['val_macro_f1_trainable_scope_mean']:>14.4f}"
              f"{m['val_macro_f1_trainable_scope_std']:>9.4f}"
              f"{m['val_accuracy_all_classes_mean']:>13.4f}"
              f"{m['train_accuracy_mean']:>10.4f}"
              f"{m['generalization_gap_mean']:>+9.4f}"
              f"{m['classes_never_predicted_val_mean']:>7.1f}")
    if historical:
        print(f"\nhistorical (NOT matched, includes the 24 NURSE files): "
              f"valF1(measurable 69-class) "
              f"{historical['val_macro_f1_measurable_mean']}"
              f" +- {historical['val_macro_f1_measurable_std']}")
    if "gate_passed" in gate:
        print(f"\nGATE: passed={gate['gate_passed']}  "
              f"A1-A0={gate['margin_A1_minus_A0']:+.4f}  "
              f"A1-A2={gate['margin_A1_minus_A2']:+.4f}  "
              f"(largest seed std {gate['largest_seed_std_across_arms']:.4f})")
        print(f"next: {gate['next_action']}")
    print(f"\nwrote artifacts to {out}")


if __name__ == "__main__":
    main()
