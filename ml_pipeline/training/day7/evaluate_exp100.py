#!/usr/bin/env python
"""Evaluate the 95-class coverage model on the official test split.

Reports the headline metrics, then splits them by capability: classes at or
above the >=10 verified-training-example floor versus the starved majority.
The split is the whole point -- a single blended number over 95 classes would
hide that most of them are unmeasurable.
"""
from __future__ import annotations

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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100"
MAN = DATA / "manifest.json"
MIN_TRAIN_RECOGNITION = 10


def load_split(name):
    d = DATA / name
    by = {}
    for npy in sorted(d.rglob("*.npy")):
        by.setdefault(npy.parent.name, []).append(npy)
    labels = sorted(by)
    l2i = {l: i for i, l in enumerate(labels)}
    X, y = [], []
    for g in labels:
        for npy in by[g]:
            seq = np.load(npy)
            if seq.shape[0] >= 5:
                X.append(pad_sequence(normalize_sequence(seq), max_len=30))
                y.append(l2i[g])
    return np.stack(X).astype(np.float32), np.array(y, np.int64), labels


def main():
    man = json.loads(MAN.read_text(encoding="utf-8"))
    sel = json.loads((OUT / "selected_config.json").read_text(encoding="utf-8"))
    X, y, labels = load_split("test")
    n = len(labels)
    per_seed = []
    for sd in sel["seeds"]:
        m = models.load_model(ROOT_PATH := PROJECT_ROOT / sel["checkpoints"][f"s{sd}"])
        yp = m.predict(X, batch_size=256, verbose=0).argmax(1)
        per_seed.append({
            "seed": sd,
            "accuracy": round(float(accuracy_score(y, yp)), 4),
            "macro_f1": round(float(f1_score(y, yp, average="macro",
                                             zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y, yp, average="weighted",
                                                zero_division=0)), 4),
            "predictions": yp.tolist(),
        })
        print(f"seed {sd}: acc={per_seed[-1]['accuracy']:.4f} "
              f"macroF1={per_seed[-1]['macro_f1']:.4f}")
    yp = np.array(per_seed[0]["predictions"])

    p, r, f1, sup = precision_recall_fscore_support(
        y, yp, labels=list(range(n)), average=None, zero_division=0)
    cm = confusion_matrix(y, yp, labels=list(range(n)))
    tr = man["per_class_counts"]["train"]
    val = man["per_class_counts"]["val"]

    per_class = []
    for i, l in enumerate(labels):
        star = tr[l] >= MIN_TRAIN_RECOGNITION
        per_class.append({
            "class": l, "train": tr[l], "val": val[l], "support": int(sup[i]),
            "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "capability": "measurable" if (star and val[l] >= 1) else "not-measurable",
        })

    measurable = [i for i, l in enumerate(labels)
                  if tr[l] >= MIN_TRAIN_RECOGNITION and val[l] >= 1]
    starved = [i for i in range(n) if i not in measurable]

    def sub(idxs, mask=None):
        yy, pp = y, yp
        if mask is not None:
            yy, pp = y[mask], yp[mask]
        if not len(idxs):
            return None
        return {
            "classes": len(idxs),
            "test_samples": int(mask.sum()) if mask is not None else int((np.isin(y, idxs)).sum()),
            "accuracy": round(float(accuracy_score(yy, pp)), 4),
            "macro_f1": round(float(f1_score(yy, pp, labels=idxs,
                                             average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(yy, pp, labels=idxs,
                                                average="weighted", zero_division=0)), 4),
        }

    res = {
        "experiment": "exp_100_coverage",
        "what_this_is": man["what_this_is"],
        "excluded_classes": man["excluded_classes_zero_verified_data"],
        "exclusion_reason": man["exclusion_reason"],
        "num_classes": n,
        "test_samples": int(X.shape[0]),
        "per_seed": per_seed,
        "headline_mean": {k: round(float(np.mean([s[k] for s in per_seed])), 4)
                          for k in ("accuracy", "macro_f1", "weighted_f1")},
        "capability_split": {
            "measurable_classes": len(measurable),
            "measurable": sub(measurable, np.isin(y, measurable)),
            "starved_classes": len(starved),
            "starved": sub(starved, np.isin(y, starved)),
        },
        "validation_of_selected": {
            "val_macro_f1_mean": sel["val_macro_f1_mean"],
            "val_accuracy_mean": sel["val_accuracy_mean"],
            "generalization_gap_mean": sel["generalization_gap_mean"],
        },
        "classes_never_predicted": sorted(
            {labels[i] for i in range(n) if (yp == i).sum() == 0}),
        "distinct_predictions_used": int(len(set(yp.tolist()))),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }
    (OUT / "evaluation_results.json").write_text(json.dumps(res, indent=2),
                                                  encoding="utf-8")
    print(f"\nCOVERAGE MODEL (95 outputs) mean over {len(per_seed)} seeds")
    h = res["headline_mean"]
    print(f"  accuracy {h['accuracy']:.4f}  macroF1 {h['macro_f1']:.4f}  "
          f"weightedF1 {h['weighted_f1']:.4f}")
    cs = res["capability_split"]
    print(f"\n  measurable classes ({cs['measurable_classes']}, >=10 train AND >=1 val):")
    print(f"    {cs['measurable']}")
    print(f"  starved classes ({cs['starved_classes']}):")
    print(f"    {cs['starved']}")
    print(f"\n  classes never predicted at all: "
          f"{len(res['classes_never_predicted'])} / {n}")
    print(f"  distinct predictions actually used: {res['distinct_predictions_used']}")
    print(f"\nwrote {OUT / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
