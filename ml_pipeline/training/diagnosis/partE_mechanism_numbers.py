#!/usr/bin/env python
"""Experiment 1 diagnosis, part E: two mechanism numbers.

Read-only. No model is trained.

  E1. LOSS MASS. The selected config uses inverse-frequency "balanced" class
      weights. That scheme does not down-weight the tiny classes, it makes every
      class contribute exactly 1/n of the loss. This measures how much of the
      training gradient is therefore spent on classes that hold a single
      example.

  E2. HEADROOM BY TIER. Separability was measured over the whole test set in
      part B. The reported baseline is dominated by classes with almost no data,
      so a low probe number there does not tell us whether the architecture is
      wrong where data exists. This repeats the probe restricted to the
      measurable subset, which is the only subset that supports a recognition
      claim.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
MODELS = ROOT / "ml_pipeline" / "models" / "final100"
OUT = ROOT / "ml_pipeline" / "models" / "diagnosis"
T, F = 30, 63


def load(name, space):
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    d = DATA / name
    by = defaultdict(list)
    for npy in sorted(d.rglob("*.npy")):
        by[npy.parent.name].append(npy)
    l2i = {l: i for i, l in enumerate(space)}
    X, y = [], []
    for g in space:
        for npy in by.get(g, []):
            s = np.load(npy)
            if s.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(s), max_len=T))
            y.append(l2i[g])
    return np.stack(X), np.array(y)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = json.loads((MODELS / "evaluation_results.json").read_text(encoding="utf-8"))
    labels = ev["label_mapping"]
    meas = ev["RECOGNITION_measure_measurable_subset"]
    meas_set = [g for g in ev["measurement_scope"]["measurable_classes"] if g in set(labels)]
    meas_idx = [labels.index(g) for g in meas_set]

    Xtr, ytr = load("train", labels)
    Xva, yva = load("val", labels)
    Xte, yte = load("test", labels)
    n = len(labels)
    counts = np.bincount(ytr, minlength=n)

    # ---------------------------------------------------------------- E1 --
    w = counts.sum() / (n * np.maximum(counts, 1.0))
    loss_mass = w * counts
    loss_mass = loss_mass / loss_mass.sum()
    sqrt_w = np.sqrt(w)
    sqrt_mass = sqrt_w * counts
    sqrt_mass = sqrt_mass / sqrt_mass.sum()
    tiny = counts <= 1
    low = counts < 10
    e1 = {
        "scheme_actually_used": "balanced (inverse frequency), config v2_official_noaug",
        "per_class_weight_min": round(float(w.min()), 3),
        "per_class_weight_max": round(float(w.max()), 3),
        "weight_ratio_max_over_min": round(float(w.max() / w.min()), 1),
        "loss_mass_pct_on_31_single_sample_classes": round(float(loss_mass[tiny].sum() * 100), 1),
        "loss_mass_pct_on_67_below_floor_classes": round(float(loss_mass[low].sum() * 100), 1),
        "train_sample_pct_in_those_31_classes": round(
            float(counts[tiny].sum() / counts.sum() * 100), 1),
        "sqrt_balanced_alternative": {
            "loss_mass_pct_on_31_single_sample_classes": round(
                float(sqrt_mass[tiny].sum() * 100), 1),
            "loss_mass_pct_on_67_below_floor_classes": round(
                float(sqrt_mass[low].sum() * 100), 1),
            "note": ("sqrt weighting halves the gradient share of the tiny "
                     "classes; it was tried as v3_official_sqrtweights and scored "
                     "0.1529 val macro-F1 against 0.1659 for balanced"),
        },
        "effective_sample_size_balanced": round(
            float(1.0 / ((counts / counts.sum() * w).sum() / counts.sum())), 1),
    }
    # effective number of classes under the weighted class distribution. Inverse
    # frequency weighting is perfectly uniform by construction, so this equals n
    # and is reported to make that explicit rather than as a finding.
    e1["effective_class_count_balanced"] = round(
        float(np.exp(-(loss_mass * np.log(np.maximum(loss_mass, 1e-12))).sum())), 1)
    e1["uniform_would_give_effective_class_count"] = round(float(n), 1)
    e1["effective_class_count_sqrt_balanced"] = round(
        float(np.exp(-(sqrt_mass * np.log(np.maximum(sqrt_mass, 1e-12))).sum())), 1)

    # ---------------------------------------------------------------- E2 --
    def nn_agreement(mask_te, feature="mean_pooled"):
        Xa = Xtr.mean(1) if feature == "mean_pooled" else Xtr.reshape(len(Xtr), -1)
        Xq = Xte.mean(1) if feature == "mean_pooled" else Xte.reshape(len(Xte), -1)
        Xa = Xa / (np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-9)
        Xq = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-9)
        agree = 0
        for k in range(len(Xq)):
            if not mask_te[k]:
                continue
            j = int(np.argmax(Xa @ Xq[k]))
            agree += int(ytr[j] == yte[k])
        tot = int(mask_te.sum())
        chance = float((counts / counts.sum())[yte[mask_te]].mean())
        return {"samples": tot, "accuracy": round(agree / max(tot, 1), 4),
                "chance": round(chance, 4),
                "lift_x": round((agree / max(tot, 1)) / max(chance, 1e-9), 2)}

    all_m = np.ones(len(yte), bool)
    meas_m = np.isin(yte, meas_idx)
    protos = np.stack([Xtr.mean(1)[ytr == k].mean(0) if (ytr == k).any()
                       else np.zeros(F) for k in range(n)])
    protos = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-9)
    proto_pred = (protos @ (Xte.mean(1) /
                            (np.linalg.norm(Xte.mean(1), axis=1, keepdims=True) + 1e-9)).T
                  ).argmax(0)
    e2 = {
        "all_test_samples": {"one_nn": nn_agreement(all_m),
                             "nearest_class_mean_accuracy":
                                 round(float((proto_pred == yte).mean()), 4),
                             "recorded_lstm_accuracy": ev["COVERAGE_measure"]["accuracy_mean"]},
        "measurable_subset_only": {
            "one_nn": nn_agreement(meas_m),
            "nearest_class_mean_accuracy": round(
                float((proto_pred[meas_m] == yte[meas_m]).mean()), 4),
            "recorded_lstm_accuracy": meas["accuracy"],
            "recorded_lstm_macro_f1": meas["macro_f1"],
            "measurable_test_samples": int(meas_m.sum()),
        },
    }
    e2["interpretation"] = (
        "if the nearest-class-mean probe matches the LSTM on the measurable "
        "subset, the architecture is not what is holding the measurable classes "
        "back; if it is far below, capacity is not being used")

    rep = {"loss_mass": e1, "headroom_by_tier": e2}
    (OUT / "diagnosis_partE.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("--- E1 LOSS MASS ---")
    print(json.dumps(e1, indent=1))
    print("\n--- E2 HEADROOM BY TIER ---")
    print(json.dumps(e2, indent=1))
    print(f"\nwrote {OUT / 'diagnosis_partE.json'}")


if __name__ == "__main__":
    main()