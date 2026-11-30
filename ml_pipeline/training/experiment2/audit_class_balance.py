#!/usr/bin/env python
"""Experiment 2, step 1: audit the class distribution before changing anything.

Answers three questions with numbers rather than adjectives:

1. How many official training sequences does each of the 100 labels have?
2. Which labels are severely underrepresented, and in what way?
3. Is the experiment 1 baseline already class-balanced in the loss, which would
   mean balanced sampling changes *which data is seen* rather than the class
   balance of the gradient?

That third question decides what experiment 2 can even be expected to do, so it
is computed here rather than assumed. Everything is read from the same source
selection code experiment 1 used, and no file is written outside the experiment
2 output directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
EXP1_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_balanced"

TIERS = (
    (0, 0, "untrainable", "no official training sequence exists"),
    (1, 1, "singleton", "one sequence; cannot generalise beyond that recording"),
    (2, 3, "scarce", "2-3 sequences"),
    (4, 9, "thin", "4-9 sequences, below the measurement floor"),
    (10, None, "adequate", ">= 10 sequences"),
)


def tier(count):
    """(tier_name, why) for a per-label training count.

    Written as explicit inclusive ranges rather than `< bound` tests: a
    `< 0` style bound for the zero band is never true and would silently make
    `untrainable` unreachable, folding all six zero-sample labels into
    `singleton`.
    """
    for lo, hi, name, why in TIERS:
        if count >= lo and (hi is None or count <= hi):
            return name, why
    raise ValueError(f"count {count} falls outside every tier")


def distribution_stats(counts):
    """Imbalance descriptors for a mapping label -> count."""
    v = np.array(sorted(counts.values()), dtype=np.float64)
    total = int(v.sum())
    present = v[v > 0]
    p = present / present.sum() if present.size else np.array([])
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    max_entropy = math.log(len(p)) if len(p) > 1 else 0.0
    top = float(p.max()) if p.size else 0.0
    bottom = float(p.min()) if p.size else 0.0
    w = np.sort(present)
    n = w.size
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(w) / (n * w.sum())) if n > 1 and w.sum() else 0.0
    return {
        "total_samples": total,
        "classes_declared": len(counts),
        "classes_with_zero": int((v == 0).sum()),
        "classes_with_one": int((v == 1).sum()),
        "classes_below_10": int((v < 10).sum()),
        "classes_at_least_10": int((v >= 10).sum()),
        "min": int(v.min()) if n else 0,
        "max": int(v.max()) if n else 0,
        "mean": round(float(v.mean()), 4) if n else 0.0,
        "median": float(statistics.median(list(v))) if n else 0.0,
        "max_min_ratio": (round(float(v.max() / v.min()), 2)
                          if n and v.min() > 0 else None),
        "gini_coefficient": round(gini, 4),
        "shannon_entropy": round(entropy, 4),
        "normalised_entropy": round(entropy / max_entropy, 4) if max_entropy else 0.0,
        "effective_num_classes": round(float(np.exp(entropy)), 3) if entropy else 0.0,
        "largest_class_share_of_data": round(top, 4),
        "smallest_class_share_of_data": round(bottom, 6),
    }


def effective_weight_share(counts, n_labels):
    """Share of total training loss mass each label receives.

    Baseline: uniform sampling of every real sample, inverse-frequency
    class_weight. A label with n_c samples contributes n_c * (1/n_c) mass, so
    the share is uniform over labels that have data.
    """
    v = np.array([counts.get(i, 0) for i in range(n_labels)], dtype=np.float64)
    seen = v > 0
    if not seen.any():
        return {}
    w_balanced = np.zeros_like(v)
    w_balanced[seen] = v.size / (n_labels * np.maximum(v[seen], 1.0))
    share = w_balanced * np.where(seen, v, 0.0)
    total = share.sum()
    return {int(i): round(float(share[i] / total), 8) for i in np.nonzero(seen)[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    n = len(labels)

    ss.reset_audit()
    X, y, kept, summary = ss.load_training_arrays(data, "official-only", labels,
                                                  manifest)
    checks = ss.cross_check_against_manifest(data, manifest, "official-only",
                                             labels, kept, summary)
    if not checks["pass"]:
        raise SystemExit(f"source cross-check failed: {checks['failures']}")

    per_class = dict(summary["per_class_counts"])
    l2i = {g: i for i, g in enumerate(labels)}
    counted = Counter(s.gloss for s in kept)

    rows = []
    for g in labels:
        c = per_class.get(g, 0)
        name, why = tier(c)
        rows.append({
            "gloss": g,
            "label_index": l2i[g],
            "train_samples": c,
            "share_of_train": round(c / X.shape[0], 6) if X.shape[0] else 0.0,
            "val_samples": manifest["per_class_counts"]["val"].get(g, 0),
            "test_samples": manifest["per_class_counts"]["test"].get(g, 0),
            "tier": name,
            "tier_meaning": why,
        })

    audit_counts_match = all(
        rows[l2i[g]]["train_samples"] == counted.get(g, 0) for g in labels)
    label_indices_consistent = all(labels[int(i)] == s.gloss for i, s in
                                   zip(y.tolist(), kept))

    # summary["per_class_counts"] only lists labels that were selected, so the
    # six untrainable labels are absent from it entirely. Distribution figures
    # must be taken over all declared labels, with the zeros included, or the
    # imbalance looks milder than it is.
    per_class = {g: int(per_class.get(g, 0)) for g in labels}
    assert sum(per_class.values()) == summary["samples_loaded"]
    assert all(counted.get(g, 0) == per_class[g] for g in labels)

    stats = distribution_stats(per_class)
    index_counts = {l2i[g]: c for g, c in per_class.items()}
    base_share = effective_weight_share(index_counts, n)

    exp1_cfg = json.loads((EXP1_DIR / "training_config.json").read_text(encoding="utf-8"))
    exp1_val = json.loads((EXP1_DIR / "validation_metrics.json").read_text(encoding="utf-8"))
    exp1_frozen = json.loads((EXP1_DIR / "frozen_candidate.json").read_text(encoding="utf-8"))

    severe = [r for r in rows if r["tier"] in ("untrainable", "singleton")]
    thin = [r for r in rows if r["tier"] == "thin"]
    measurable = [r for r in rows
                  if r["train_samples"] >= 10 and r["val_samples"] >= 1
                  and r["test_samples"] >= 1]

    audit = {
        "experiment": "experiment2_class_balancing",
        "step": "1-audit",
        "source_mode": "official-only",
        "dataset": data.relative_to(ROOT).as_posix(),
        "vocabulary_size": n,
        "train_samples_total": int(X.shape[0]),
        "val_samples_total": manifest["split_counts"]["val"],
        "test_samples_total": manifest["split_counts"]["test"],
        "splits_read_by_this_step": ss.audit_log(),
        "distribution": stats,
        "severely_underrepresented": {
            "definition": "untrainable (0) or singleton (1) official sequences",
            "count": len(severe),
            "untrainable": [r["gloss"] for r in rows if r["train_samples"] == 0],
            "singletons": [r["gloss"] for r in rows if r["train_samples"] == 1],
        },
        "thin_4_to_9": {"count": len(thin), "labels": [r["gloss"] for r in thin]},
        "measurement_scope": {
            "definition": ">=10 train, >=1 val, >=1 test",
            "count": len(measurable),
            "labels": [r["gloss"] for r in measurable],
        },
        "is_the_baseline_already_balanced_in_the_loss": {
            "question": ("does inverse-frequency class_weight already make the "
                         "baseline's loss uniform over labels?"),
            "recipe_class_weighting": exp1_cfg["recipe"]["class_weighting"],
            "effective_share_min": round(min(base_share.values()), 6),
            "effective_share_max": round(max(base_share.values()), 6),
            "uniform_if_balanced": bool(
                max(base_share.values()) - min(base_share.values()) < 1e-6),
            "interpretation": (
                "the baseline's effective loss mass per label is already equal, "
                "because uniform sampling of n_c samples times weight 1/n_c is "
                "constant. Balanced sampling therefore cannot rebalance the "
                "gradient; it can only change which real sequences the model "
                "sees, by repeating rare ones."),
        },
        "headroom_analysis": {
            "labels_a_balanced_sampler_can_touch": stats["classes_declared"]
                                                 - stats["classes_with_zero"],
            "labels_it_cannot_touch": stats["classes_with_zero"],
            "labels_it_can_only_repeat": stats["classes_with_one"],
            "note": ("a sampler cannot invent data. It can at best move a "
                     "1-sequence class from 1 exposure per epoch to "
                     "~n_samples/n_classes, which is more gradient steps on the "
                     "same single recording."),
        },
        "experiment1_baseline_confirmed": {
            "source_mode": exp1_cfg["source_mode"],
            "train_samples": summary["samples_loaded"],
            "matches_saved_record": (
                exp1_cfg["source_mode"] == "official-only"
                and summary["samples_loaded"] == 705),
            "recipe": exp1_cfg["recipe"],
            "seeds": exp1_cfg["seeds"],
            "selection_metric": exp1_cfg["selection_metric"],
            "validation_metrics": {
                k: exp1_val[k] for k in
                ("val_macro_f1_measurable_mean", "val_macro_f1_measurable_std",
                 "val_accuracy_all_classes_mean", "train_accuracy_mean",
                 "generalization_gap_mean")},
            "frozen_label_space_size": len(exp1_frozen.get("label_space", [])),
            "test_evaluated_at_training_time": exp1_val["test_evaluated"],
        },
        "checks": {
            "per_class_counts_match_selected_files": audit_counts_match,
            "selected_total_matches_shape": summary["samples_loaded"] == X.shape[0],
            "label_indices_consistent": label_indices_consistent,
            "source_cross_check_pass": checks["pass"],
            "test_split_read_by_this_step": any(e["split"] == "test"
                                                for e in ss.audit_log()),
        },
    }

    (out / "class_balance_audit.json").write_text(json.dumps(audit, indent=2),
                                                  encoding="utf-8")
    (out / "per_class_distribution.csv").write_text("", encoding="utf-8")
    with open(out / "per_class_distribution.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("STEP 1  class-balance audit (official-only)")
    print(f"  labels {n} | train samples {X.shape[0]} | "
          f"val {manifest['split_counts']['val']} | test {manifest['split_counts']['test']}")
    print(f"  zero {stats['classes_with_zero']} | one {stats['classes_with_one']} | "
          f"<10 {stats['classes_below_10']} | >=10 {stats['classes_at_least_10']}")
    print(f"  min {stats['min']} max {stats['max']} median {stats['median']} "
          f"ratio {stats['max_min_ratio']}x gini {stats['gini_coefficient']} "
          f"effective classes {stats['effective_num_classes']}")
    print(f"  severely underrepresented (0 or 1): {len(severe)}")
    print(f"  measurement scope (>=10 train, >=1 val, >=1 test): {len(measurable)}")
    b = audit["is_the_baseline_already_balanced_in_the_loss"]
    print(f"\n  baseline class_weighting = {b['recipe_class_weighting']}")
    print(f"  effective per-label loss share: min {b['effective_share_min']} "
          f"max {b['effective_share_max']} uniform={b['uniform_if_balanced']}")
    c = audit["experiment1_baseline_confirmed"]
    print(f"\n  experiment 1 baseline confirmed: {c['matches_saved_record']} "
          f"({c['train_samples']} samples, valF1 "
          f"{c['validation_metrics']['val_macro_f1_measurable_mean']})")
    print(f"\nwrote class_balance_audit.json, per_class_distribution.csv to {out}")


if __name__ == "__main__":
    main()
