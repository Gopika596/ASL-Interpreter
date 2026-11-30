#!/usr/bin/env python
"""Experiment 2, step 3: evaluate the balanced arm against experiment 1.

Refuses to run until `frozen_candidate.json` exists, so the test split cannot be
read before selection is complete.

Both arms are scored in this one process, on the same official test arrays, in
the same 100-label space. The experiment 1 checkpoints are re-scored rather than
quoted from their saved numbers, which removes any doubt that the two rows of the
comparison saw identical samples.

The question this experiment actually asks is not "did the headline number go
up" but "did the rare labels improve without the well-supplied labels paying for
it". So every metric is also broken out by the step 1 tier:

    untrainable  0 official sequences   balanced sampling cannot touch these
    singleton    1                     can only repeat one recording
    scarce       2-3
    thin         4-9
    adequate    >=10                   the labels that could lose out

A per-tier table that improves on the rare tiers while collapsing on the
adequate tier is a different finding from a uniform small gain, and only the
breakdown distinguishes them.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow.keras import models  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment2.audit_class_balance import tier  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_balanced"
EXP1_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
MIN_TRAIN_FLOOR = 10
TIER_ORDER = ("adequate", "thin", "scarce", "singleton", "untrainable")


def overall(y, p, n):
    return {
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro",
                                         zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y, p, average="weighted",
                                               zero_division=0)), 4),
        "classes": n,
    }


def per_class(y, p, n):
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=list(range(n)), average=None, zero_division=0)
    return (list(pr), list(rc), list(f1), list(sup))


def scope_scores(y, p, idxs):
    """Metrics over a subset, with macro figures taken over exactly that subset."""
    mask = np.isin(y, idxs)
    if not len(idxs) or not mask.any():
        return {"classes": len(idxs), "test_samples": 0, "accuracy": None,
                "macro_f1": None}
    pr, rc, f1, _ = precision_recall_fscore_support(
        y[mask], p[mask], labels=idxs, average=None, zero_division=0)
    return {
        "classes": len(idxs),
        "test_samples": int(mask.sum()),
        "accuracy": round(float(accuracy_score(y[mask], p[mask])), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "macro_precision": round(float(np.mean(pr)), 4),
        "macro_recall": round(float(np.mean(rc)), 4),
    }


def score_arm(checkpoints, X, y, n):
    rows = []
    for sd, path in sorted(checkpoints.items(), key=lambda kv: int(kv[0])):
        m = models.load_model(path)
        if m.output_shape[-1] != n:
            raise SystemExit(f"{path} has {m.output_shape[-1]} outputs, expected {n}")
        p = m.predict(X, batch_size=512, verbose=0).argmax(1)
        rows.append({"seed": int(sd), "predictions": p})
    return rows


def mean_over_seeds(rows, fn):
    return round(float(np.mean([fn(r["predictions"]) for r in rows])), 4)


def spread_over_seeds(rows, fn):
    return round(float(np.std([fn(r["predictions"]) for r in rows])), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()

    frozen_path = out / "frozen_candidate.json"
    if not frozen_path.is_file():
        raise SystemExit(f"{frozen_path.name} missing: selection must finish and "
                         "be frozen before the test split is read")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    cfg = json.loads((out / "training_config.json").read_text(encoding="utf-8"))
    bal_val = json.loads((out / "validation_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((out / "class_balance_audit.json").read_text(encoding="utf-8"))
    exp1_cfg = json.loads((EXP1_DIR / "training_config.json").read_text(encoding="utf-8"))
    exp1_val = json.loads((EXP1_DIR / "validation_metrics.json").read_text(encoding="utf-8"))

    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)
    if "label_space" not in frozen:
        raise SystemExit("frozen_candidate.json has no label_space: cannot prove "
                         "the checkpoints were trained against this vocabulary")
    if list(frozen["label_space"]) != labels:
        raise SystemExit("frozen candidate label space does not match the manifest")

    print("Reading the official test split once.", flush=True)
    Xte, yte, _, te_summary = ss.load_evaluation_arrays(data, "test", labels)

    exp1_ck = {sd.replace("s", ""): ROOT / rel
               for sd, rel in exp1_cfg["checkpoints"].items()}
    exp2_ck = {sd.replace("s", ""): ROOT / rel
               for sd, rel in cfg["checkpoints"].items()}

    print("Scoring experiment 1 checkpoints on these exact arrays.", flush=True)
    r1 = score_arm(exp1_ck, Xte, yte, n)
    print("Scoring experiment 2 checkpoints on these arrays.", flush=True)
    r2 = score_arm(exp2_ck, Xte, yte, n)

    identical = (len(r1) == len(r2)
                 and all(r["predictions"].shape == yte.shape for r in r1 + r2))

    counts_by_label = {}
    with open(out / "per_class_distribution.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            counts_by_label[r["gloss"]] = int(r["train_samples"])
    tiers = {g: tier(c)[0] for g, c in counts_by_label.items()}

    measurable = [labels.index(g) for g in labels
                  if counts_by_label.get(g, 0) >= MIN_TRAIN_FLOOR
                  and manifest["per_class_counts"]["val"].get(g, 0) >= 1
                  and manifest["per_class_counts"]["test"].get(g, 0) >= 1]

    def arm_summary(rows, tag):
        per_seed_pc = [per_class(yte, r["predictions"], n) for r in rows]
        averaged = [list(np.mean([pc[k] for pc in per_seed_pc], axis=0))
                    for k in range(4)]
        return {
            "arm": tag,
            "overall_over_100_labels": {
                "accuracy": mean_over_seeds(rows, lambda p: accuracy_score(yte, p)),
                "accuracy_std": spread_over_seeds(rows, lambda p: accuracy_score(yte, p)),
                "macro_f1": mean_over_seeds(rows, lambda p: f1_score(yte, p, average="macro", zero_division=0)),
                "macro_f1_std": spread_over_seeds(rows, lambda p: f1_score(yte, p, average="macro", zero_division=0)),
                "weighted_f1": mean_over_seeds(rows, lambda p: f1_score(yte, p, average="weighted", zero_division=0)),
                "weighted_f1_std": spread_over_seeds(rows, lambda p: f1_score(yte, p, average="weighted", zero_division=0)),
                "test_samples": int(yte.shape[0]),
                "caveat": ("the 6 untrainable labels can never be correct, so "
                           "this is a vocabulary-coverage statistic"),
            },
            "measurable_scope": {
                k: v for k, v in scope_scores(yte, rows[0]["predictions"],
                                              measurable).items()
            },
            "per_seed": [
                {"seed": r["seed"],
                 "overall": overall(yte, r["predictions"], n),
                 "measurable": scope_scores(yte, r["predictions"], measurable)}
                for r in rows],
            "_per_class": {"precision": averaged[0], "recall": averaged[1],
                           "f1": averaged[2], "support": averaged[3],
                           "averaged_over_seeds": [r["seed"] for r in rows]},
        }

    s1 = arm_summary(r1, "experiment1_official_only_baseline")
    s2 = arm_summary(r2, "experiment2_balanced_sampling")

    def tier_block(name, rows):
        """Seed-averaged tier metrics, so the tier table is not one lucky seed."""
        idxs = [labels.index(g) for g, t in tiers.items() if t == name]
        if not idxs:
            return {"classes": 0, "test_samples": 0}
        accs, mfs, mrs, supported = [], [], [], 0
        for r in rows:
            p = r["predictions"]
            mask = np.isin(yte, idxs)
            pr, rc, f1, sup = precision_recall_fscore_support(
                yte, p, labels=idxs, average=None, zero_division=0)
            accs.append(float(accuracy_score(yte[mask], p[mask])))
            mfs.append(float(np.mean(f1)))
            mrs.append(float(np.mean(rc)))
            supported += int(sum(1 for s in sup if s > 0))
        return {
            "classes": len(idxs),
            "train_samples": sum(counts_by_label[g] for g in labels
                                 if tiers[g] == name),
            "test_samples": int(np.isin(yte, idxs).sum()),
            "test_supported_classes_per_seed": supported // max(len(rows), 1),
            "accuracy_on_this_tier": round(float(np.mean(accs)), 4),
            "accuracy_per_seed": [round(a, 4) for a in accs],
            "macro_f1": round(float(np.mean(mfs)), 4),
            "macro_f1_per_seed": [round(m, 4) for m in mfs],
            "macro_recall": round(float(np.mean(mrs)), 4),
        }

    tier_rows = []
    for name in TIER_ORDER:
        b1 = tier_block(name, r1)
        b2 = tier_block(name, r2)
        tier_rows.append({
            "tier": name,
            "train_samples": b1["train_samples"],
            "classes": b1["classes"],
            "test_samples": b1["test_samples"],
            "baseline_accuracy": b1.get("accuracy_on_this_tier"),
            "balanced_accuracy": b2.get("accuracy_on_this_tier"),
            "accuracy_delta": (None if b1.get("accuracy_on_this_tier") is None
                               or b2.get("accuracy_on_this_tier") is None
                               else round(b2["accuracy_on_this_tier"]
                                          - b1["accuracy_on_this_tier"], 4)),
            "baseline_macro_f1": b1.get("macro_f1"),
            "balanced_macro_f1": b2.get("macro_f1"),
            "macro_f1_delta": (None if b1.get("macro_f1") is None
                               or b2.get("macro_f1") is None
                               else round(b2["macro_f1"] - b1["macro_f1"], 4)),
            "baseline_macro_recall": b1.get("macro_recall"),
            "balanced_macro_recall": b2.get("macro_recall"),
            "baseline_accuracy_per_seed": b1.get("accuracy_per_seed"),
            "balanced_accuracy_per_seed": b2.get("accuracy_per_seed"),
        })

    p1 = s1.pop("_per_class")
    p2 = s2.pop("_per_class")
    per_class_rows = []
    for i, g in enumerate(labels):
        per_class_rows.append({
            "gloss": g,
            "label_index": i,
            "train_samples": counts_by_label[g],
            "tier": tiers[g],
            "test_support": round(float(p1["support"][i]), 2),
            "baseline_precision": round(float(p1["precision"][i]), 4),
            "balanced_precision": round(float(p2["precision"][i]), 4),
            "baseline_recall": round(float(p1["recall"][i]), 4),
            "balanced_recall": round(float(p2["recall"][i]), 4),
            "baseline_f1": round(float(p1["f1"][i]), 4),
            "balanced_f1": round(float(p2["f1"][i]), 4),
            "f1_delta": round(float(p2["f1"][i] - p1["f1"][i]), 4),
        })

    supported = [r for r in per_class_rows if r["test_support"] > 0]
    adequate_supported = [r for r in supported if r["tier"] == "adequate"]
    rare_supported = [r for r in supported
                      if r["tier"] in ("singleton", "scarce", "thin")]

    def agg(rows, key):
        return round(float(np.mean([r[key] for r in rows])), 4) if rows else None

    results = {
        "experiment": "experiment2_class_balancing",
        "step": "3-evaluate",
        "treatment": cfg["treatment"],
        "recipe_identical_to_experiment_1": cfg["recipe_identical_to_experiment_1"],
        "source_mode": "official-only",
        "vocabulary_size": n,
        "label_space": labels,
        "test_split": "official MS-ASL test, unchanged, read once after freezing",
        "test_samples": int(yte.shape[0]),
        "test_by_source": te_summary["by_source"],
        "both_arms_scored_on_identical_arrays": identical,
        "experiment1": s1,
        "experiment2": s2,
        "measurable_scope_classes": [labels[i] for i in measurable],
        "by_training_tier_seed_averaged": tier_rows,
        "rare_vs_adequate": {
            "note": ("the question the experiment asks: did rare labels improve, "
                     "and did the well-supplied labels pay for it"),
            "rare_supported_classes": len(rare_supported),
            "rare_baseline_mean_f1": agg(rare_supported, "baseline_f1"),
            "rare_balanced_mean_f1": agg(rare_supported, "balanced_f1"),
            "rare_f1_delta": (None if not rare_supported
                              else round(agg(rare_supported, "balanced_f1")
                                         - agg(rare_supported, "baseline_f1"), 4)),
            "adequate_supported_classes": len(adequate_supported),
            "adequate_baseline_mean_f1": agg(adequate_supported, "baseline_f1"),
            "adequate_balanced_mean_f1": agg(adequate_supported, "balanced_f1"),
            "adequate_f1_delta": (
                None if not adequate_supported
                else round(agg(adequate_supported, "balanced_f1")
                           - agg(adequate_supported, "baseline_f1"), 4)),
        },
        "generalization_gap": {
            "note": ("train accuracy measured on the 705 real sequences; "
                     "validation accuracy on the official val split"),
            "experiment1": {
                "train_accuracy": exp1_val["train_accuracy_mean"],
                "val_accuracy": exp1_val["val_accuracy_all_classes_mean"],
                "gap": exp1_val["generalization_gap_mean"]},
            "experiment2": {
                "train_accuracy": bal_val["train_accuracy_mean"],
                "val_accuracy": bal_val["val_accuracy_all_classes_mean"],
                "gap": bal_val["generalization_gap_mean"]},
            "gap_delta": round(bal_val["generalization_gap_mean"]
                               - exp1_val["generalization_gap_mean"], 4),
        },
        "validation_selection_signal": {
            "experiment1_val_macro_f1_measurable":
                exp1_val["val_macro_f1_measurable_mean"],
            "experiment1_std": exp1_val["val_macro_f1_measurable_std"],
            "experiment2_val_macro_f1_measurable":
                bal_val["val_macro_f1_measurable_mean"],
            "experiment2_std": bal_val["val_macro_f1_measurable_std"],
            "delta": round(bal_val["val_macro_f1_measurable_mean"]
                           - exp1_val["val_macro_f1_measurable_mean"], 4),
            "per_seed_experiment1": [s["val_macro_f1_measurable"]
                                     for s in exp1_val["per_seed"]],
            "per_seed_experiment2": [s["val_macro_f1_measurable"]
                                     for s in bal_val["per_seed"]],
        },
        "sampler_effect": {
            "unique_sequences_per_epoch_mean":
                bal_val["unique_sequences_per_epoch_mean"],
            "sequences_available": bal_val["train_sequences_available"],
            "diversity_retained": round(
                bal_val["unique_sequences_per_epoch_mean"]
                / bal_val["train_sequences_available"], 4),
            "classes_sampled": cfg["sampler"]["classes_sampled"],
            "classes_declared": n,
            "classes_never_sampled": cfg["sampler"]["classes_never_sampled"],
            "class_weight_used": cfg["class_weight"],
            "dataset_files_modified": cfg["dataset_files_modified"],
        },
        "per_class": per_class_rows,
        "confusion_matrix_labels": labels,
        "confusion_matrix_experiment1": confusion_matrix(
            yte, r1[0]["predictions"], labels=list(range(n))).tolist(),
        "confusion_matrix_experiment2": confusion_matrix(
            yte, r2[0]["predictions"], labels=list(range(n))).tolist(),
        "confusion_matrix_seed": r1[0]["seed"],
        "test_used_for_checkpoint_selection": False,
        "test_used_for_hyperparameter_choice": False,
    }

    (out / "evaluation_results.json").write_text(json.dumps(results, indent=2),
                                                 encoding="utf-8")

    with open(out / "per_class_metrics.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0]))
        w.writeheader()
        w.writerows(per_class_rows)
    with open(out / "confusion_matrix.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for l, row in zip(labels, results["confusion_matrix_experiment2"]):
            w.writerow([l] + [int(v) for v in row])

    comparison = {
        "identical_test_samples": identical,
        "test_samples": int(yte.shape[0]),
        "test_by_source": te_summary["by_source"],
        "recipe_identical": cfg["recipe_identical_to_experiment_1"],
        "single_variable": ("batch sampling policy and the class weighting that "
                            "necessarily pairs with it; architecture, "
                            "preprocessing, optimiser, learning rate, batch "
                            "size, epochs, patience, seeds, source selection "
                            "and epoch size are unchanged"),
        "overall_over_100_labels": {
            "experiment1": s1["overall_over_100_labels"],
            "experiment2": s2["overall_over_100_labels"],
            "accuracy_delta": round(
                s2["overall_over_100_labels"]["accuracy"]
                - s1["overall_over_100_labels"]["accuracy"], 4),
            "macro_f1_delta": round(
                s2["overall_over_100_labels"]["macro_f1"]
                - s1["overall_over_100_labels"]["macro_f1"], 4),
            "weighted_f1_delta": round(
                s2["overall_over_100_labels"]["weighted_f1"]
                - s1["overall_over_100_labels"]["weighted_f1"], 4),
        },
        "measurable_scope": {
            "classes": len(measurable),
            "test_samples": s1["measurable_scope"]["test_samples"],
            "experiment1": s1["measurable_scope"],
            "experiment2": s2["measurable_scope"],
        },
        "by_training_tier": tier_rows,
        "rare_vs_adequate": results["rare_vs_adequate"],
        "generalization_gap": results["generalization_gap"],
        "validation_selection_signal": results["validation_selection_signal"],
        "sampler_effect": results["sampler_effect"],
        "test_used_for_selection": False,
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2),
                                         encoding="utf-8")

    print(f"\nidentical test arrays for both arms: {identical}  "
          f"({yte.shape[0]} samples)")
    print(f"\nOVERALL, all {n} labels")
    print(f"  experiment 1  acc {s1['overall_over_100_labels']['accuracy']:.4f}"
          f"  macroF1 {s1['overall_over_100_labels']['macro_f1']:.4f}"
          f"  weightedF1 {s1['overall_over_100_labels']['weighted_f1']:.4f}")
    print(f"  experiment 2  acc {s2['overall_over_100_labels']['accuracy']:.4f}"
          f"  macroF1 {s2['overall_over_100_labels']['macro_f1']:.4f}"
          f"  weightedF1 {s2['overall_over_100_labels']['weighted_f1']:.4f}")
    print(f"\nMEASURABLE SCOPE ({len(measurable)} classes, "
          f"{s1['measurable_scope']['test_samples']} samples)")
    print(f"  experiment 1  acc {s1['measurable_scope']['accuracy']}  "
          f"macroF1 {s1['measurable_scope']['macro_f1']}")
    print(f"  experiment 2  acc {s2['measurable_scope']['accuracy']}  "
          f"macroF1 {s2['measurable_scope']['macro_f1']}")
    print("\nBY TRAINING TIER (mean of both seeds)")
    for t in tier_rows:
        print(f"  {t['tier']:<12} n={t['classes']:>3} train={t['train_samples']:>3}"
              f"  acc {t['baseline_accuracy']} -> {t['balanced_accuracy']}"
              f"  macroF1 {t['baseline_macro_f1']} -> {t['balanced_macro_f1']}")
    r = results["rare_vs_adequate"]
    print(f"\n  rare supported classes  mean F1 {r['rare_baseline_mean_f1']}"
          f" -> {r['rare_balanced_mean_f1']} (delta {r['rare_f1_delta']})")
    print(f"  adequate supported      mean F1 {r['adequate_baseline_mean_f1']}"
          f" -> {r['adequate_balanced_mean_f1']} (delta {r['adequate_f1_delta']})")
    g = results["generalization_gap"]
    print(f"\n  gap  experiment 1 {g['experiment1']['gap']:+.4f}"
          f" -> experiment 2 {g['experiment2']['gap']:+.4f}")
    print(f"\nwrote evaluation_results.json, comparison.json, "
          f"per_class_metrics.csv, confusion_matrix.csv to {out}")


if __name__ == "__main__":
    main()
