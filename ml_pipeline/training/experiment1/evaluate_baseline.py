#!/usr/bin/env python
"""Experiment 1: evaluate the frozen candidate and compare like-for-like.

Refuses to run until `frozen_candidate.json` exists, so the test split cannot be
read before selection is complete. Test is the official MS-ASL test split,
loaded official-only and read once.

Both models are scored here, in one process, on the same arrays and the same
100-label space:

  * the experiment 1 candidate (true `official-only`, 705 train sequences)
  * the existing 100-class baseline checkpoints in `ml_pipeline/models/final100`

Re-scoring the prior baseline rather than quoting its saved numbers removes any
doubt that the two rows of the comparison saw identical test samples.

Measurement scopes, reported and never mixed:
  * PRIMARY, like-for-like: the 29 classes the prior evaluation used, 111 test
    samples. Both models are compared here and only here.
  * SECONDARY, coverage only: all 100 labels blended. A vocabulary-coverage
    statistic, not a recognition estimate.
  * TERTIARY, coverage only: each model's own >=10-training-example floor. These
    sets differ between the models, so the rows sit side by side and are not a
    head-to-head score.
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

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
PRIOR_DIR = ROOT / "ml_pipeline" / "models" / "final100"
PRIOR_CONFIG = PRIOR_DIR / "selected_config.json"
PRIOR_EVAL = PRIOR_DIR / "evaluation_results.json"
MIN_TRAIN_FLOOR = 10


def scope_metrics(y, p, idxs):
    """Metrics restricted to `idxs`. Macro figures are computed over exactly
    those labels, so an unmeasured label cannot dilute the average."""
    mask = np.isin(y, idxs)
    if not len(idxs) or not mask.any():
        return {"classes": len(idxs), "test_samples": 0}
    pr, rc, f1, sup = precision_recall_fscore_support(
        y[mask], p[mask], labels=idxs, average=None, zero_division=0)
    return {
        "classes": len(idxs),
        "test_samples": int(mask.sum()),
        "accuracy": round(float(accuracy_score(y[mask], p[mask])), 4),
        "macro_f1": round(float(np.mean(f1)), 4),
        "weighted_f1": round(
            float(np.average(f1, weights=sup)) if sup.sum() else 0.0, 4),
        "macro_precision": round(float(np.mean(pr)), 4),
        "macro_recall": round(float(np.mean(rc)), 4),
    }


def mean_of(rows, key, with_std=False):
    vals = [r[key] for r in rows]
    out = {f"{key}_mean": round(float(np.mean(vals)), 4)}
    if with_std:
        out[f"{key}_std"] = round(float(np.std(vals)), 4)
    return out


def score_checkpoints(checkpoints, X, y, n):
    rows = []
    for sd, path in sorted(checkpoints.items(), key=lambda kv: int(kv[0])):
        m = models.load_model(path)
        if m.output_shape[-1] != n:
            raise SystemExit(
                f"model {path} has {m.output_shape[-1]} outputs but the label "
                f"space is {n}")
        p = m.predict(X, batch_size=512, verbose=0).argmax(1)
        rows.append({
            "seed": int(sd),
            "accuracy_all": round(float(accuracy_score(y, p)), 4),
            "macro_f1_all": round(float(f1_score(y, p, average="macro",
                                                 zero_division=0)), 4),
            "weighted_f1_all": round(float(f1_score(y, p, average="weighted",
                                                     zero_division=0)), 4),
            "predictions": p.tolist(),
        })
    return rows


def per_class_counts_under_mode(data_dir, mode):
    """Per-class train counts for a source mode, resolved on disk, no arrays."""
    sel = ss.resolve_split_files(data_dir, "train", mode)
    out = {}
    for s in sel.samples:
        out[s.gloss] = out.get(s.gloss, 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()

    frozen_path = out / "frozen_candidate.json"
    if not frozen_path.is_file():
        raise SystemExit(
            f"{frozen_path.name} missing: selection must finish and be frozen "
            "before the test split is read")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    cfg = json.loads((out / "training_config.json").read_text(encoding="utf-8"))
    src = json.loads((out / "source_manifest.json").read_text(encoding="utf-8"))
    manifest = ss.read_manifest(data)
    prior_eval = json.loads(PRIOR_EVAL.read_text(encoding="utf-8"))
    prior_cfg = json.loads(PRIOR_CONFIG.read_text(encoding="utf-8"))

    labels = list(manifest["classes"])
    n = len(labels)
    # The frozen record carries the label space the checkpoints were built
    # against. If it is absent the checkpoints cannot be proven to match, so
    # abort rather than silently scoring against the manifest's indices.
    if "label_space" not in frozen:
        raise SystemExit(
            "frozen_candidate.json has no label_space: cannot prove the "
            "checkpoints were trained against this vocabulary. Re-run "
            "train_baseline.py")
    if list(frozen["label_space"]) != labels:
        raise SystemExit(
            "frozen candidate label space does not match the manifest: "
            f"{len(frozen['label_space'])} frozen vs {len(labels)} manifest "
            "labels; refusing to score against possibly-wrong indices")

    print("Reading the official test split once.", flush=True)
    Xte, yte, _, te_summary = ss.load_evaluation_arrays(data, "test", labels)
    print(f"  test {Xte.shape} from {te_summary['by_source']}", flush=True)

    prior_ck = {sd.replace("s", ""): ROOT / rel
                for sd, rel in prior_cfg["checkpoints"].items()}
    cand_ck = {sd.replace("s", ""): ROOT / rel
               for sd, rel in cfg["checkpoints"].items()}

    print("Scoring the prior baseline checkpoints on these exact arrays.",
          flush=True)
    prior_rows = score_checkpoints(prior_ck, Xte, yte, n)
    print("Scoring the experiment 1 candidate checkpoints on these arrays.",
          flush=True)
    cand_rows = score_checkpoints(cand_ck, Xte, yte, n)

    identical = (len(prior_rows) == len(cand_rows)
                 and all(len(r["predictions"]) == len(yte)
                         for r in prior_rows + cand_rows))

    primary_classes = prior_eval["measurement_scope"]["measurable_classes"]
    absent = [g for g in primary_classes if g not in labels]
    if absent:
        raise SystemExit(f"primary comparison scope is not in the label space: {absent}")
    primary_idxs = [labels.index(g) for g in primary_classes]

    def attach_scope(rows, idxs):
        return [{**r, "primary_scope": scope_metrics(yte, np.array(r["predictions"]),
                                                    idxs)} for r in rows]

    prior_rows = attach_scope(prior_rows, primary_idxs)
    cand_rows = attach_scope(cand_rows, primary_idxs)

    def primary_agg(rows):
        rws = [r["primary_scope"] for r in rows]
        return {
            "classes": rws[0]["classes"],
            "test_samples": rws[0]["test_samples"],
            "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rws])), 4),
            "accuracy_std": round(float(np.std([r["accuracy"] for r in rws])), 4),
            "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in rws])), 4),
            "macro_f1_std": round(float(np.std([r["macro_f1"] for r in rws])), 4),
            "weighted_f1_mean": round(float(np.mean(
                [r["weighted_f1"] for r in rws])), 4),
        }

    prior_pri = primary_agg(prior_rows)
    cand_pri = primary_agg(cand_rows)
    prior_all = {**mean_of(prior_rows, "accuracy_all", True),
                 **mean_of(prior_rows, "macro_f1_all", True),
                 **mean_of(prior_rows, "weighted_f1_all")}
    cand_all = {**mean_of(cand_rows, "accuracy_all", True),
                **mean_of(cand_rows, "macro_f1_all", True),
                **mean_of(cand_rows, "weighted_f1_all")}

    prior_counts = dict(manifest["per_class_counts"]["train"])
    candidate_counts = per_class_counts_under_mode(data, cfg["source_mode"])

    def floor_scope(counts):
        return [g for g in labels
                if counts.get(g, 0) >= MIN_TRAIN_FLOOR
                and manifest["per_class_counts"]["val"].get(g, 0) >= 1
                and manifest["per_class_counts"]["test"].get(g, 0) >= 1]

    def own_scope(rows, scope):
        idxs = [labels.index(g) for g in scope]
        rws = [scope_metrics(yte, np.array(r["predictions"]), idxs) for r in rows]
        return {
            "classes": len(scope),
            "test_samples": rws[0]["test_samples"],
            "accuracy_mean": round(float(np.mean([r["accuracy"] for r in rws])), 4),
            "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in rws])), 4),
        }

    prior_scope = floor_scope(prior_counts)
    candidate_scope = floor_scope(candidate_counts)

    results = {
        "experiment": "experiment1_source_controlled_baseline",
        "run": cfg["run"],
        "source_mode": cfg["source_mode"],
        "candidate_training_data": {
            "samples": src["splits"]["train"]["samples_loaded"],
            "by_source": src["splits"]["train"]["by_source"],
            "classes_with_train_examples":
                src["splits"]["train"]["classes_with_at_least_one_sample"],
            "labels_with_zero_train_examples":
                src["splits"]["train"]["classes_with_zero_samples"],
        },
        "prior_baseline_training_data": {
            "source_mode_claimed_by_its_saved_config": "official-only",
            "source_mode_actually_fitted": "official+auxiliary",
            "samples": 896,
            "by_source": {"auxiliary": 191, "official": 705},
            "why": ("c99/train.py::load_split used rglob('*.npy') and ignored "
                    "Config.use_aux, so the auxiliary sequences were included "
                    "in a run labelled official-only"),
        },
        "vocabulary_size": n,
        "label_space": labels,
        "test_split": ("official MS-ASL test, unchanged, read once after the "
                       "candidate was frozen"),
        "test_samples": int(Xte.shape[0]),
        "test_by_source": te_summary["by_source"],
        "both_models_scored_on_identical_arrays": identical,
        "prior_baseline_checkpoints": {k: v.relative_to(ROOT).as_posix()
                                       for k, v in prior_ck.items()},
        "candidate_checkpoints": {k: v.relative_to(ROOT).as_posix()
                                  for k, v in cand_ck.items()},
        "PRIMARY_like_for_like_29_class_scope": {
            "what": ("the 29 classes the prior evaluation measured, so both "
                     "models are compared on one fixed vocabulary"),
            "classes": primary_classes,
            "prior_baseline": prior_pri,
            "candidate": cand_pri,
            "accuracy_delta_candidate_minus_prior": round(
                cand_pri["accuracy_mean"] - prior_pri["accuracy_mean"], 4),
            "macro_f1_delta_candidate_minus_prior": round(
                cand_pri["macro_f1_mean"] - prior_pri["macro_f1_mean"], 4),
        },
        "SECONDARY_coverage_all_100_labels": {
            "what": ("all 100 labels blended. A vocabulary-coverage statistic, "
                     "not a recognition estimate: most labels lack the data"),
            "prior_baseline": prior_all,
            "candidate": cand_all,
            "accuracy_delta_candidate_minus_prior": round(
                cand_all["accuracy_all_mean"] - prior_all["accuracy_all_mean"], 4),
        },
        "TERTIARY_each_model_own_training_floor": {
            "what": ("classes with >=10 training examples under each model's "
                     "OWN source policy. The two sets are different sizes, so "
                     "these rows are coverage diagnostics, not a head-to-head "
                     "score"),
            "prior_baseline": {**own_scope(prior_rows, prior_scope),
                               "classes_list": prior_scope,
                               "floor": MIN_TRAIN_FLOOR},
            "candidate": {**own_scope(cand_rows, candidate_scope),
                          "classes_list": candidate_scope,
                          "floor": MIN_TRAIN_FLOOR},
            "classes_only_in_candidate_scope": sorted(
                set(candidate_scope) - set(prior_scope)),
            "classes_only_in_prior_scope": sorted(
                set(prior_scope) - set(candidate_scope)),
        },
        "per_seed": {
            "prior_baseline": [{k: v for k, v in r.items() if k != "predictions"}
                               for r in prior_rows],
            "candidate": [{k: v for k, v in r.items() if k != "predictions"}
                          for r in cand_rows],
        },
        "classes_never_predicted": {
            "candidate_seed_first": sorted(
                {labels[i] for i in range(n)
                 if (np.array(cand_rows[0]["predictions"]) == i).sum() == 0}),
            "prior_baseline_seed_first": sorted(
                {labels[i] for i in range(n)
                 if (np.array(prior_rows[0]["predictions"]) == i).sum() == 0}),
        },
        "validation_metrics": {
            "candidate": frozen["validation_metrics"],
            "prior_baseline": prior_cfg["validation_metrics"],
            "note": ("the prior row is labelled official-only in its own "
                     "metadata but was fitted with auxiliary data included"),
        },
        "test_used_for_checkpoint_selection": False,
        "test_used_for_hyperparameter_choice": False,
    }

    p = np.array(cand_rows[0]["predictions"])
    cm = confusion_matrix(yte, p, labels=list(range(n)))
    results["confusion_matrix"] = cm.tolist()
    results["confusion_matrix_from_seed"] = cand_rows[0]["seed"]
    results["confusion_matrix_prior_baseline_seed_first"] = confusion_matrix(
        yte, np.array(prior_rows[0]["predictions"]), labels=list(range(n))).tolist()
    (out / "evaluation_results.json").write_text(json.dumps(results, indent=2),
                                                 encoding="utf-8")

    with open(out / "confusion_matrix.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for l, r in zip(labels, cm):
            w.writerow([l] + [int(x) for x in r])

    comparison = {
        "identical_test_samples": identical,
        "test_samples": int(Xte.shape[0]),
        "test_by_source": te_summary["by_source"],
        "primary_like_for_like": {
            "scope": f"{len(primary_classes)} classes, "
                     f"{prior_pri['test_samples']} test samples, identical for "
                     "both models",
            "prior_baseline": prior_pri,
            "candidate": cand_pri,
            "accuracy_delta": round(
                cand_pri["accuracy_mean"] - prior_pri["accuracy_mean"], 4),
            "macro_f1_delta": round(
                cand_pri["macro_f1_mean"] - prior_pri["macro_f1_mean"], 4),
        },
        "coverage_all_100_labels": {
            "prior_baseline": prior_all,
            "candidate": cand_all,
            "accuracy_delta": round(
                cand_all["accuracy_all_mean"] - prior_all["accuracy_all_mean"], 4),
        },
        "interpretation_limits": [
            ("this is not a single-variable ablation: the prior run's "
             "official-only label did not exclude auxiliary data, so the "
             "comparison is the corrected baseline against what was actually "
             "trained before"),
            ("a lower score is the expected consequence of removing 191 "
             "training sequences, not evidence that the correction is wrong"),
            ("per-seed spread on 2 seeds is wide; no accuracy claim should be "
             "made from these numbers alone"),
        ],
        "test_used_for_selection": False,
        "test_used_for_checkpoint_selection": False,
    }
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2),
                                         encoding="utf-8")

    print(f"\nPRIMARY {len(primary_classes)}-class scope, "
          f"{prior_pri['test_samples']} test samples, identical arrays: "
          f"{identical}")
    print(f"  prior baseline  acc {prior_pri['accuracy_mean']:.4f}"
          f" +/-{prior_pri['accuracy_std']:.4f}"
          f"  macroF1 {prior_pri['macro_f1_mean']:.4f}"
          f" +/-{prior_pri['macro_f1_std']:.4f}")
    print(f"  candidate       acc {cand_pri['accuracy_mean']:.4f}"
          f" +/-{cand_pri['accuracy_std']:.4f}"
          f"  macroF1 {cand_pri['macro_f1_mean']:.4f}"
          f" +/-{cand_pri['macro_f1_std']:.4f}")
    print(f"  delta           acc {comparison['primary_like_for_like']['accuracy_delta']:+.4f}"
          f"  macroF1 {comparison['primary_like_for_like']['macro_f1_delta']:+.4f}")
    print(f"\nCOVERAGE all {n} labels (not a recognition result)")
    print(f"  prior baseline  acc {prior_all['accuracy_all_mean']:.4f}"
          f"  macroF1 {prior_all['macro_f1_all_mean']:.4f}")
    print(f"  candidate       acc {cand_all['accuracy_all_mean']:.4f}"
          f"  macroF1 {cand_all['macro_f1_all_mean']:.4f}")
    print(f"\nwrote evaluation_results.json, comparison.json, "
          f"confusion_matrix.csv to {out}")


if __name__ == "__main__":
    main()