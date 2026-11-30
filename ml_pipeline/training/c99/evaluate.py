#!/usr/bin/env python
"""Evaluate the validation-selected 99-class model on the untouched test split.

Refuses to run without selected_config.json, so test cannot be read before
selection. The test split is the official MS-ASL test set, unchanged.

The central reporting rule: a 99-class output layer is VOCABULARY COVERAGE.
Only 28 of the 99 classes are measurable (>=10 verified training examples and
an independent validation and test example), and only 108 of the 362 test
samples come from those classes. So the report leads with the measurable
subset and presents the blended 99-class figures separately, explicitly
labelled as coverage rather than recognition.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from tensorflow.keras import models  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)

from app.ml.preprocessing import normalize_sequence, pad_sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def load_test(data, label_space):
    d = Path(data) / "test"
    by = {}
    for npy in sorted(d.rglob("*.npy")):
        by.setdefault(npy.parent.name, []).append(npy)
    l2i = {l: i for i, l in enumerate(label_space)}
    X, y = [], []
    for g in label_space:
        for npy in by.get(g, []):
            s = np.load(npy)
            if s.shape[0] >= 5:
                X.append(pad_sequence(normalize_sequence(s), max_len=30))
                y.append(l2i[g])
    return np.stack(X).astype(np.float32), np.array(y, np.int64)


def subset_metrics(y, p, idxs, mask):
    yy, pp = y[mask], p[mask]
    if not len(idxs) or not mask.any():
        return None
    return {
        "classes": len(idxs),
        "test_samples": int(mask.sum()),
        "accuracy": round(float(accuracy_score(yy, pp)), 4),
        "macro_f1": round(float(f1_score(yy, pp, labels=idxs, average="macro",
                                         zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(yy, pp, labels=idxs, average="weighted",
                                             zero_division=0)), 4),
        "macro_precision": round(float(precision_recall_fscore_support(
            yy, pp, labels=idxs, average="macro", zero_division=0)[0]), 4),
        "macro_recall": round(float(precision_recall_fscore_support(
            yy, pp, labels=idxs, average="macro", zero_division=0)[1]), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()

    sel_path = out / "selected_config.json"
    if not sel_path.is_file():
        raise SystemExit("selected_config.json missing: selection must finish first")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    cov = json.loads(args.coverage.resolve().read_text(encoding="utf-8"))
    labels = man["classes"]
    # reconcile declared vocabulary with the model width actually built
    train_glosses = {q.parent.name for q in (data / "train").rglob("*.npy")}
    labels = [g for g in labels if g in train_glosses]
    dropped = sorted(set(man["classes"]) - set(labels))
    if dropped:
        print(f"reconciled: {len(dropped)} declared classes are not in this "
              f"model and are excluded from evaluation: {dropped}")
    n = len(labels)

    X, y = load_test(data, labels)
    seeds = sorted(int(k[1:]) for k in sel["checkpoints"])
    per_seed = []
    for sd in seeds:
        m = models.load_model(ROOT / sel["checkpoints"][f"s{sd}"])
        if m.output_shape[-1] != n:
            raise SystemExit("model/data class mismatch")
        p = m.predict(X, batch_size=512, verbose=0).argmax(1)
        per_seed.append({
            "seed": sd,
            "accuracy_all": round(float(accuracy_score(y, p)), 4),
            "macro_f1_all": round(float(f1_score(y, p, average="macro",
                                                 zero_division=0)), 4),
            "weighted_f1_all": round(float(f1_score(y, p, average="weighted",
                                                     zero_division=0)), 4),
            "predictions": p.tolist(),
        })
        print(f"seed {sd}: acc(all)={per_seed[-1]['accuracy_all']:.4f} "
              f"macroF1(all)={per_seed[-1]['macro_f1_all']:.4f}")

    p = np.array(per_seed[0]["predictions"])
    # union of both sources: the coverage audit was computed before NURSE was
    # recovered, so on its own it would silently drop the newly measurable class
    meas = sorted(set(cov["groups"]["measurable"])
                  | set(man.get("measurement_scope", {}).get("measurable_classes", [])))
    meas = [g for g in meas if g in set(labels)]
    meas_idxs = [labels.index(g) for g in meas]
    meas_mask = np.isin(y, meas_idxs)
    unmeasurable_idxs = [i for i in range(n) if i not in meas_idxs]
    unmeas_mask = np.isin(y, unmeasurable_idxs)

    out_res = {
        "experiment": "exp_99",
        "vocabulary_size": n,
        "label_mapping": labels,
        "excluded_class": {
            "gloss": cov["vocabulary"]["excluded"],
            "reason": cov["vocabulary"]["exclusion_reason"],
            "also_absent_from_this_variant": dropped,
        },
        "test_split": ("official MS-ASL test, unchanged, read once after "
                       "model selection"),
        "test_samples": int(X.shape[0]),
        "per_seed_all_classes": per_seed,
        "COVERAGE_measure": {
            "what": ("metrics over all 99 classes blended. This is vocabulary "
                     "coverage, NOT recognition: most classes lack the data for "
                     "a meaningful score"),
            "accuracy_mean": round(float(np.mean([s["accuracy_all"]
                                                  for s in per_seed])), 4),
            "accuracy_std": round(float(np.std([s["accuracy_all"]
                                                for s in per_seed])), 4),
            "macro_f1_mean": round(float(np.mean([s["macro_f1_all"]
                                                  for s in per_seed])), 4),
            "weighted_f1_mean": round(float(np.mean([s["weighted_f1_all"]
                                                      for s in per_seed])), 4),
        },
        "RECOGNITION_measure_measurable_subset": {
            "what": ("metrics restricted to the 28 classes with >=10 verified "
                     "training examples and an independent validation and test "
                     "example. Only these support a recognition claim"),
            **subset_metrics(y, p, meas_idxs, meas_mask),
        },
        "unmeasurable_subset": {
            "what": ("classes with <10 verified training examples or missing "
                     "validation/test data; reported so the coverage gap is visible"),
            **subset_metrics(y, p, unmeasurable_idxs, unmeas_mask),
        },
        "measurement_scope": {
            "measurable_classes": meas,
            "classes_without_validation_from_manifest": man.get("measurement_scope", {}).get(
                "classes_without_validation", []),
            "classes_without_validation": cov["groups"]["no_validation_example"],
            "classes_without_test": cov["groups"]["no_test_example"],
            "test_samples_from_measurable": int(meas_mask.sum()),
            "test_samples_total": int(len(y)),
            "measurable_share_of_test": round(float(meas_mask.mean()), 4),
        },
        "validation_of_selected": sel["validation_metrics"],
        "generalization_gap": sel["validation_metrics"]["generalization_gap_mean"],
        "classes_never_predicted": sorted(
            {labels[i] for i in range(n) if (p == i).sum() == 0}),
        "distinct_predictions_used": int(len(set(p.tolist()))),
    }

    pr, rc, f1, sup = precision_recall_fscore_support(
        y, p, labels=list(range(n)), average=None, zero_division=0)
    cm = confusion_matrix(y, p, labels=list(range(n)))
    cls_meta = {c["gloss"]: c for c in cov["classes"]}
    for c in man.get("measurement_scope", {}).get("measurable_classes", []):
        cls_meta.setdefault(c, {"gloss": c,
                                "verified_train": man["per_class_counts"]["train"].get(c, 0),
                                "has_val": man["per_class_counts"]["val"].get(c, 0) >= 1,
                                "unmeasurable_reasons": []})
    for g in labels:
        cls_meta.setdefault(g, {"gloss": g,
                                "verified_train": man["per_class_counts"]["train"].get(g, 0),
                                "has_val": man["per_class_counts"]["val"].get(g, 0) >= 1,
                                "unmeasurable_reasons": []})
    meas_set = set(meas)
    out_res["per_class"] = [
        {"class": labels[i], "index": i,
         "verified_train": cls_meta[labels[i]]["verified_train"],
         "has_val": cls_meta[labels[i]]["has_val"],
         "support": int(sup[i]),
         "precision": round(float(pr[i]), 4), "recall": round(float(rc[i]), 4),
         "f1": round(float(f1[i]), 4),
         "measurable": labels[i] in meas_set,
         "unmeasurable_reasons": cls_meta[labels[i]]["unmeasurable_reasons"]}
        for i in range(n)]
    out_res["confusion_matrix"] = cm.tolist()
    (out / "evaluation_results.json").write_text(json.dumps(out_res, indent=2),
                                                 encoding="utf-8")

    with open(out / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for l, r in zip(labels, cm):
            w.writerow([l] + [int(x) for x in r])

    sweep = json.loads((out / "sweep_results.json").read_text(encoding="utf-8"))
    with open(out / "curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "epoch", "train_loss", "train_accuracy",
                    "val_loss", "val_accuracy_all",
                    "val_macro_f1_measurable", "learning_rate"])
        for s in sweep:
            for sd in s["seeds"]:
                for e in sd["per_epoch"]:
                    w.writerow([s["config"]["name"], sd["seed"], e["epoch"],
                                e["train_loss"], e["train_accuracy"], e["val_loss"],
                                e["val_accuracy_all"],
                                e["val_macro_f1_measurable"], ""])
    (out / "curves_selected.csv").write_text(
        (out / "curves.csv").read_text(encoding="utf-8"), encoding="utf-8")

    cov_m = out_res["COVERAGE_measure"]
    rec = out_res["RECOGNITION_measure_measurable_subset"]
    print(f"\nEXP_99  vocabulary {n} classes  |  test {len(y)} samples")
    print(f"\nCOVERAGE measure (all 99 blended) - NOT a recognition result:")
    print(f"  accuracy {cov_m['accuracy_mean']:.4f} +/-{cov_m['accuracy_std']:.4f}"
          f"   macroF1 {cov_m['macro_f1_mean']:.4f}"
          f"   weightedF1 {cov_m['weighted_f1_mean']:.4f}")
    print(f"\nRECOGNITION measure (measurable subset only):")
    print(f"  classes {rec['classes']}   test samples {rec['test_samples']}"
          f" ({out_res['measurement_scope']['measurable_share_of_test']:.1%} of test)")
    print(f"  accuracy {rec['accuracy']:.4f}   macroF1 {rec['macro_f1']:.4f}"
          f"   weightedF1 {rec['weighted_f1']:.4f}")
    print(f"\noverfitting gap (train acc - val acc, all classes): "
          f"{out_res['generalization_gap']:+.4f}")
    print(f"classes never predicted: {len(out_res['classes_never_predicted'])}/{n}"
          f"   distinct predictions used: {out_res['distinct_predictions_used']}")
    print(f"\nwrote {out / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()