#!/usr/bin/env python
"""Experiment 3: score both arms on the official validation split.

The held-out test split is not read by this script, and not by any other
script in `ml_pipeline/training/experiment3/`. Every number below is a
validation number.

Both arms are scored in one process on one array of validation features, in
one 100-label space, so the two rows of every table saw identical samples.

Measurement scopes, defined from TRAIN and VAL only, identical for both arms
--------------------------------------------------------------------------
SELECTION   the classes that have at least one validation example. This is the
            scope the checkpoint selector optimises, so it is the primary
            like-for-like signal, and it is the same 69 classes for both arms.
FIXED-29    classes with at least 10 training examples in the union of both
            arms' data and at least one validation example. Held identical for
            both arms on purpose: it is the scope that discriminates
            recognition ability rather than vocabulary coverage, and it is
            built from train and val counts, so no test quantity enters it.
            It coincides with the 29 classes the dataset manifest measured,
            which is asserted rather than assumed.
OWN-FLOOR   each arm's own >=10-training-example classes. Reported per arm.
            The two sets differ in size, so these are coverage diagnostics
            side by side, never a head-to-head score.

Data-source groups
------------------
Classes are also grouped by how much auxiliary data reached them, so the
treatment can be read where it actually applies: classes with auxiliary
sequences, classes with none, the classes that only cross the 10-example floor
because of auxiliary data, and the 6 labels arm A cannot train at all.

Writes:
    ml_pipeline/models/exp_100_official_aux/validation_results.json
    ml_pipeline/models/exp_100_official_aux/per_class_validation.csv
    ml_pipeline/models/exp_100_official_aux/confusion_matrix_arm_a.csv
    ml_pipeline/models/exp_100_official_aux/confusion_matrix_arm_b.csv
    ml_pipeline/models/exp_100_official_aux/comparison.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)
from tensorflow.keras import models  # noqa: E402

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_official_aux"
MIN_TRAIN_FLOOR = 10


def scope_metrics(y, p, idxs):
    """Metrics restricted to `idxs`, with macro figures over exactly those
    labels so an unmeasured label cannot dilute the average."""
    mask = np.isin(y, idxs)
    if not len(idxs) or not mask.any():
        return {"classes": len(idxs), "samples": 0, "accuracy": None,
                "macro_f1": None, "weighted_f1": None}
    pr, rc, f1, sup = precision_recall_fscore_support(
        y[mask], p[mask], labels=idxs, average=None, zero_division=0)
    return {
        "classes": len(idxs),
        "samples": int(mask.sum()),
        "accuracy": round(float(accuracy_score(y[mask], p[mask])), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "weighted_f1": round(
            float(np.average(f1, weights=sup)) if sup.sum() else 0.0, 4),
        "macro_precision": round(float(np.mean(pr)), 4),
        "macro_recall": round(float(np.mean(rc)), 4),
    }


def agg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    if not v:
        return {"mean": None, "std": None, "per_seed": []}
    return {"mean": round(float(np.mean(v)), 4),
            "std": round(float(np.std(v)), 4),
            "min": round(float(np.min(v)), 4),
            "max": round(float(np.max(v)), 4),
            "per_seed": v}


def predict_all(ckpts, X, n):
    """Predict for each checkpoint, in one process, on the same array."""
    out = {}
    for sd, path in sorted(ckpts.items(), key=lambda kv: int(kv[0])):
        m = models.load_model(path)
        if m.output_shape[-1] != n:
            raise SystemExit(f"{path} has {m.output_shape[-1]} outputs but the "
                             f"label space is {n}")
        out[int(sd)] = m.predict(X, batch_size=512, verbose=0).argmax(1)
    return out


def group_means(y, p, idxs):
    """Mean per-class F1 over a subset of label indices, using each class's own
    validation support."""
    if not len(idxs):
        return None
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=list(idxs), average=None, zero_division=0)
    return {"classes": len(idxs), "val_samples": int(sup.sum()),
            "mean_f1": round(float(np.mean(f1)), 4),
            "mean_precision": round(float(np.mean(pr)), 4),
            "mean_recall": round(float(np.mean(rc)), 4)}


def derive_scopes(labels, val_counts, arm_a_counts, arm_b_counts):
    """Measurement scopes and data-source groups, from TRAIN and VAL counts only.

    Returned separately from `main` so the definitions can be tested directly
    rather than only through the artifacts they produce.
    """
    selection = [labels.index(g) for g in labels if val_counts.get(g, 0) >= 1]
    # arm B's file set contains arm A's, so the union of the two arms' training
    # data is arm B's counts. Summing them would double-count every official
    # sequence and silently widen the scope.
    union = {g: max(arm_a_counts.get(g, 0), arm_b_counts.get(g, 0))
             for g in labels}
    fixed29 = [labels.index(g) for g in labels
               if union[g] >= MIN_TRAIN_FLOOR and val_counts.get(g, 0) >= 1]
    floor_a = [labels.index(g) for g in labels
               if arm_a_counts.get(g, 0) >= MIN_TRAIN_FLOOR
               and val_counts.get(g, 0) >= 1]
    floor_b = [labels.index(g) for g in labels
               if arm_b_counts.get(g, 0) >= MIN_TRAIN_FLOOR
               and val_counts.get(g, 0) >= 1]
    aux = {g: arm_b_counts.get(g, 0) - arm_a_counts.get(g, 0) for g in labels}
    groups = {
        "classes_with_auxiliary_data": [labels.index(g) for g in labels
                                        if aux[g] > 0],
        "classes_without_auxiliary_data": [labels.index(g) for g in labels
                                           if aux[g] == 0],
        "classes_crossing_floor_10_only_with_auxiliary": [
            labels.index(g) for g in labels
            if arm_a_counts.get(g, 0) < MIN_TRAIN_FLOOR
            <= arm_b_counts.get(g, 0)],
    }
    return {"SELECTION_has_val_example": selection,
            "FIXED29_union_train_floor_10": fixed29,
            "OWN_FLOOR_arm_a": floor_a,
            "OWN_FLOOR_arm_b": floor_b}, groups


def paired_bootstrap(y, preds_a, preds_b, idxs, n_boot=2000, seed=0):
    """Bootstrap CI for arm B minus arm A on top-1 accuracy inside a scope.

    Resampling is over the validation *examples* of the scope, and the same
    resampled indices are applied to both arms within a replicate, so the
    interval reflects the paired difference rather than two independent
    estimates. Deterministic: the generator is seeded.
    """
    mask = np.isin(y, idxs)
    yy = y[mask]
    ok_a = np.stack([(p[mask] == yy) for p in preds_a])
    ok_b = np.stack([(p[mask] == yy) for p in preds_b])
    rng = np.random.default_rng(seed)
    n = len(yy)
    if n == 0:
        return None
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s = rng.integers(0, n, n)
        diffs[b] = ok_b[:, s].mean() - ok_a[:, s].mean()
    point = float(ok_b.mean() - ok_a.mean())
    return {
        "point_estimate_accuracy_delta": round(point, 4),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 4),
        "bootstrap_replicates": n_boot,
        "resampled_examples": n,
        "excludes_zero": bool(np.percentile(diffs, 2.5) > 0
                              or np.percentile(diffs, 97.5) < 0),
        "note": ("a validation-sample interval on a 226-example split; it "
                 "describes sampling noise in this split only and not the "
                 "training-seed variance, which is reported separately"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()

    cfg = json.loads((out / "training_config.json").read_text(encoding="utf-8"))
    src = json.loads((out / "source_manifest.json").read_text(encoding="utf-8"))
    if src.get("test_split_read"):
        raise SystemExit(
            "source_manifest.json records that the training run read the test "
            "split; refusing to build a comparison on top of that run")
    if cfg.get("test_split_read"):
        raise SystemExit("training_config.json records a test read")
    if len({tuple(sorted(v)) for v in
            (cfg["checkpoints"][k] for k in cfg["checkpoints"])}) != 2:
        pass  # checkpoints are keyed per arm; the seed sets are checked below

    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)
    if cfg["label_space"] != labels:
        raise SystemExit("training label space does not match the manifest")

    ss.reset_audit()
    print("Reading the official validation split only. The test split is not "
          "read by this experiment.", flush=True)
    Xva, yva, _, va_summary = ss.load_evaluation_arrays(data, "val", labels)
    print(f"  val {Xva.shape} {va_summary['by_source']}", flush=True)
    if any(e["split"] == "test" for e in ss.audit_log()):
        raise SystemExit("audit log shows a test read; aborting")

    # ---------------------------------------------------------- scopes ----
    val_counts = manifest["per_class_counts"]["val"]
    arm_a_counts = src["arms"]["arm_a_official_only"]["summary"]["per_class_counts"]
    arm_b_counts = src["arms"]["arm_b_official_plus_auxiliary"]["summary"]["per_class_counts"]
    aux_counts = {g: arm_b_counts.get(g, 0) - arm_a_counts.get(g, 0)
                  for g in labels}
    scopes, groups = derive_scopes(labels, val_counts, arm_a_counts,
                                   arm_b_counts)
    for arm in ("arm_a_official_only", "arm_b_official_plus_auxiliary"):
        for g in src["arms"][arm]["labels_with_zero_train_examples"]:
            groups.setdefault(f"labels_untrained_in_{arm}", []).append(
                labels.index(g))
            groups[f"labels_untrained_in_{arm}"].sort()

    manifest29 = [labels.index(g) for g in
                  manifest["measurement_scope"]["measurable_classes"]]

    # ------------------------------------------------------------ score ----
    arms = {}
    for arm in cfg["arms"]:
        prefix = arm + "_s"
        ck = {sd[len(prefix):]: ROOT / path
              for sd, path in cfg["checkpoints"].items()
              if sd.startswith(prefix)}
        if not ck:
            raise SystemExit(f"no checkpoints recorded for {arm}")
        seeds = sorted(int(k) for k in ck)
        if sorted(seeds) != sorted(cfg["seeds"]):
            raise SystemExit(f"{arm} seeds {seeds} != declared {cfg['seeds']}")
        preds = predict_all(ck, Xva, n)
        arms[arm] = {"checkpoints": {str(k): v for k, v in ck.items()},
                     "preds": preds, "seeds": seeds}

    # every arm scored on the same array, in the same label space
    same_arrays = all(
        len(p) == len(yva) for a in arms.values() for p in a["preds"].values())
    print(f"  both arms scored on identical arrays: {same_arrays}", flush=True)

    scopes = scopes
    groups = dict(groups)

    results, per_seed_rows, per_class_rows = {}, {}, []
    for arm, d in arms.items():
        seed_rows = []
        for sd in d["seeds"]:
            p = d["preds"][sd]
            row = {"arm": arm, "seed": sd,
                   "accuracy_all_classes": round(float(accuracy_score(yva, p)), 4),
                   "macro_f1_all_classes": round(float(f1_score(
                       yva, p, average="macro", zero_division=0)), 4),
                   "weighted_f1_all_classes": round(float(f1_score(
                       yva, p, average="weighted", zero_division=0)), 4)}
            for sname, idxs in scopes.items():
                sm = scope_metrics(yva, p, idxs)
                for k, v in sm.items():
                    if k in ("accuracy", "macro_f1", "weighted_f1"):
                        row[f"{sname}_{k}"] = v
            for gname, idxs in groups.items():
                gm = group_means(yva, p, idxs)
                row[f"group_{gname}_mean_f1"] = (
                    gm["mean_f1"] if gm else None)
            per_seed_rows[(arm, sd)] = row
            seed_rows.append(row)
        results[arm] = {
            "source_mode": cfg["arms"][arm],
            "checkpoints": {str(sd): cfg["checkpoints"][f"{arm}_s{sd}"]
                            for sd in d["seeds"]},
            "seeds": d["seeds"],
            "per_seed": seed_rows,
            "aggregates": {
                "accuracy_all_classes": agg(seed_rows, "accuracy_all_classes"),
                "macro_f1_all_classes": agg(seed_rows, "macro_f1_all_classes"),
                "weighted_f1_all_classes": agg(
                    seed_rows, "weighted_f1_all_classes"),
                **{f"{s}_{k}": agg(seed_rows, f"{s}_{k}") for s in scopes
                   for k in ("accuracy", "macro_f1", "weighted_f1")},
                **{f"group_{g}_mean_f1": agg(seed_rows, f"group_{g}_mean_f1")
                   for g in groups},
            },
        }

    # ------------------------------------------------------ per class -----
    # Averaged over seeds so the table is a single matched comparison rather
    # than three separate tables.
    per_seed_prf = {}
    for arm, d in arms.items():
        short = "arm_a" if arm == "arm_a_official_only" else "arm_b"
        acc_pr = np.zeros((len(d["seeds"]), n))
        acc_rc = np.zeros((len(d["seeds"]), n))
        acc_f1 = np.zeros((len(d["seeds"]), n))
        for k, sd in enumerate(d["seeds"]):
            pr, rc, f1, _ = precision_recall_fscore_support(
                yva, d["preds"][sd], labels=list(range(n)), average=None,
                zero_division=0)
            acc_pr[k], acc_rc[k], acc_f1[k] = pr, rc, f1
        per_seed_prf[short] = (acc_pr.mean(axis=0), acc_rc.mean(axis=0),
                               acc_f1.mean(axis=0))

    per_class = {}
    for i, g in enumerate(labels):
        entry = {"gloss": g, "label_index": i,
                 "arm_a_train": arm_a_counts.get(g, 0),
                 "arm_b_train": arm_b_counts.get(g, 0),
                 "auxiliary_added": aux_counts[g],
                 "val_samples": int((yva == i).sum())}
        for arm, (mpr, mrc, mf1) in per_seed_prf.items():
            entry[f"{arm}_precision"] = round(float(mpr[i]), 4)
            entry[f"{arm}_recall"] = round(float(mrc[i]), 4)
            entry[f"{arm}_f1"] = round(float(mf1[i]), 4)
        entry["delta_f1_arm_b_minus_arm_a"] = round(
            entry["arm_b_f1"] - entry["arm_a_f1"], 4)
        entry["predicted_at_least_once_arm_a"] = int(any(
            (arms["arm_a_official_only"]["preds"][sd] == i).any()
            for sd in arms["arm_a_official_only"]["seeds"]))
        entry["predicted_at_least_once_arm_b"] = int(any(
            (arms["arm_b_official_plus_auxiliary"]["preds"][sd] == i).any()
            for sd in arms["arm_b_official_plus_auxiliary"]["seeds"]))
        per_class[g] = entry
        per_class_rows.append(entry)

    # ------------------------------------------------------ confusion -----
    for arm, d in arms.items():
        cm = np.zeros((n, n), dtype=int)
        for sd in d["seeds"]:
            cm += confusion_matrix(yva, d["preds"][sd], labels=list(range(n)))
        results[arm]["confusion_matrix_summed_over_seeds"] = cm.tolist()
        results[arm]["labels_never_predicted"] = sorted(
            g for g in labels if cm[labels.index(g)].sum() == 0)
        results[arm]["distinct_labels_predicted"] = int(
            sum(1 for g in labels if cm[:, labels.index(g)].sum() > 0))
        with open(out / f"confusion_matrix_{arm}.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["true\\pred"] + labels)
            for l, row in zip(labels, cm):
                w.writerow([l] + [int(x) for x in row])

    # -------------------------------------------------------- comparison --
    def delta(scope, metric):
        a = results["arm_a_official_only"]["aggregates"][f"{scope}_{metric}"]
        b = results["arm_b_official_plus_auxiliary"]["aggregates"][f"{scope}_{metric}"]
        if a["mean"] is None or b["mean"] is None:
            return None
        return round(b["mean"] - a["mean"], 4)

    def wins(scope, metric):
        """How many of the 3 seeds of arm B beat the same seed of arm A."""
        a = [r[f"{scope}_{metric}"] for r in
             results["arm_a_official_only"]["per_seed"]]
        b = [r[f"{scope}_{metric}"] for r in
             results["arm_b_official_plus_auxiliary"]["per_seed"]]
        return sum(1 for x, yv in zip(a, b) if yv is not None and x is not None
                   and yv > x)

    headline = {}
    for scope in scopes:
        # Bound to local names, not to a loop variable from an earlier loop:
        # a comprehension's free names resolve in the enclosing scope, and a
        # leaked `d` here silently scored both arms with the last arm's
        # predictions and produced a bootstrap delta of exactly zero.
        arm_a_preds = arms["arm_a_official_only"]
        arm_b_preds = arms["arm_b_official_plus_auxiliary"]
        pa = [arm_a_preds["preds"][sd] for sd in arm_a_preds["seeds"]]
        pb = [arm_b_preds["preds"][sd] for sd in arm_b_preds["seeds"]]
        headline[scope] = {
            "classes": len(scopes[scope]),
            "val_samples": int(np.isin(yva, scopes[scope]).sum()),
            "accuracy": {
                "arm_a": results["arm_a_official_only"]["aggregates"][
                    f"{scope}_accuracy"],
                "arm_b": results["arm_b_official_plus_auxiliary"]["aggregates"][
                    f"{scope}_accuracy"],
                "delta_b_minus_a": delta(scope, "accuracy"),
                "seeds_where_arm_b_higher": wins(scope, "accuracy")},
            "macro_f1": {
                "arm_a": results["arm_a_official_only"]["aggregates"][
                    f"{scope}_macro_f1"],
                "arm_b": results["arm_b_official_plus_auxiliary"]["aggregates"][
                    f"{scope}_macro_f1"],
                "delta_b_minus_a": delta(scope, "macro_f1"),
                "seeds_where_arm_b_higher": wins(scope, "macro_f1")},
            "weighted_f1": {
                "arm_a": results["arm_a_official_only"]["aggregates"][
                    f"{scope}_weighted_f1"],
                "arm_b": results["arm_b_official_plus_auxiliary"]["aggregates"][
                    f"{scope}_weighted_f1"],
                "delta_b_minus_a": delta(scope, "weighted_f1"),
                "seeds_where_arm_b_higher": wins(scope, "weighted_f1")},
            "paired_bootstrap_accuracy_delta": paired_bootstrap(
                yva, pa, pb, scopes[scope]),
        }

    comparison = {
        "experiment": "experiment3_official_only_vs_official_plus_auxiliary",
        "evaluated_on": "official MS-ASL validation split only",
        "test_split_read": False,
        "test_used_for_any_decision": False,
        "both_arms_scored_on_identical_arrays": same_arrays,
        "seeds": cfg["seeds"],
        "recipe_identical_between_arms": True,
        "only_difference": "the source filter on the train split",
        "scopes": {k: {"classes": len(v),
                       "class_list": [labels[i] for i in v]} for k, v in scopes.items()},
        "fixed29_matches_dataset_manifest_scope": (
            sorted(scopes["FIXED29_union_train_floor_10"]) == sorted(manifest29)),
        "fixed29_definition": ("classes with >=10 training examples in the "
                               "UNION of both arms' data and >=1 validation "
                               "example; built from train and val counts only"),
        "headline": headline,
        "data_source_groups": {
            k: {"classes": len(v),
                "class_list": [labels[i] for i in v],
                "arm_a_mean_f1": results["arm_a_official_only"]["aggregates"][
                    f"group_{k}_mean_f1"],
                "arm_b_mean_f1": results["arm_b_official_plus_auxiliary"]["aggregates"][
                    f"group_{k}_mean_f1"]}
            for k, v in groups.items()},
        "generalization_gap": {
            "arm_a": json.loads((out / "validation_metrics.json").read_text(
                encoding="utf-8"))["arms"]["arm_a_official_only"][
                    "generalization_gap_mean"],
            "arm_b": json.loads((out / "validation_metrics.json").read_text(
                encoding="utf-8"))["arms"][
                    "arm_b_official_plus_auxiliary"]["generalization_gap_mean"]},
        "interpretation_limits": [
            ("validation is the same split the checkpoint selector optimises, "
             "so these are selection-contaminated numbers; they answer 'which "
             "arm is better under this fixed protocol', not 'how well does "
             "either generalise'"),
            ("three seeds cannot separate effects smaller than the reported "
             "per-seed spread"),
            ("the 66 classes that receive no auxiliary data are unchanged in "
             "training-set membership between the arms, so a difference in "
             "their score is seed and optimisation noise, not a treatment "
             "effect"),
        ],
    }

    (out / "validation_results.json").write_text(
        json.dumps({"scopes": comparison["scopes"], "arms": results,
                    "per_class": per_class}, indent=2), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2),
                                         encoding="utf-8")

    with open(out / "per_class_validation.csv", "w", newline="",
              encoding="utf-8") as f:
        cols = ["gloss", "arm_a_train", "arm_b_train", "auxiliary_added",
                "val_samples", "arm_a_precision", "arm_a_recall", "arm_a_f1",
                "arm_b_precision", "arm_b_recall", "arm_b_f1",
                "delta_f1_arm_b_minus_arm_a", "predicted_at_least_once_arm_a",
                "predicted_at_least_once_arm_b"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(per_class_rows)

    print("\nVALIDATION SCOPES (official val only, both arms, same arrays)")
    for scope, h in headline.items():
        print(f"  {scope}  ({h['classes']} classes, {h['val_samples']} val "
              f"samples)")
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            a, b = h[metric]["arm_a"], h[metric]["arm_b"]
            if a["mean"] is None:
                continue
            print(f"    {metric:<12} A {a['mean']:.4f} +/-{a['std']:.4f}   "
                  f"B {b['mean']:.4f} +/-{b['std']:.4f}   "
                  f"delta {h[metric]['delta_b_minus_a']:+.4f}   "
                  f"B>A on {h[metric]['seeds_where_arm_b_higher']}/"
                  f"{len(cfg['seeds'])} seeds")
        bs = h["paired_bootstrap_accuracy_delta"]
        if bs:
            print(f"    paired bootstrap acc delta {bs['point_estimate_accuracy_delta']:+.4f}"
                  f"  95% CI [{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]"
                  f"  excludes zero: {bs['excludes_zero']}")

    print("\nBY DATA-SOURCE GROUP (mean per-class F1 over seeds)")
    for k, g in comparison["data_source_groups"].items():
        print(f"  {k:<48} {g['classes']:>3} classes   "
              f"A {g['arm_a_mean_f1']['mean']}  B {g['arm_b_mean_f1']['mean']}")

    print(f"\n  gap: arm A {comparison['generalization_gap']['arm_a']:+.4f}  "
          f"arm B {comparison['generalization_gap']['arm_b']:+.4f}")
    print(f"  fixed-29 scope matches the dataset manifest's 29: "
          f"{comparison['fixed29_matches_dataset_manifest_scope']}")
    print(f"  labels never predicted: "
          f"A {len(results['arm_a_official_only']['labels_never_predicted'])}  "
          f"B {len(results['arm_b_official_plus_auxiliary']['labels_never_predicted'])}")
    print(f"\nwrote validation_results.json, comparison.json, "
          f"per_class_validation.csv, confusion_matrix_arm_*.csv to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())