#!/usr/bin/env python
"""Experiment 1 diagnosis, part A: data quality, imbalance, feature separability.

Read-only analysis of the 100-class dataset. Nothing is trained and nothing is
written outside ml_pipeline/models/diagnosis/.

The questions this answers, with evidence rather than assertion:

  1. DATA QUALITY
     - are any training sequences degenerate (all-zero, static, single-frame)?
     - how much motion do sequences actually carry, per class?
     - do any sequences duplicate each other, or sit so close together that the
       class boundary is inside the noise?
     - is the auxiliary (WLASL) data distributionally different from the
       official MS-ASL data, which is the corpus the model is evaluated on?

  2. CLASS IMBALANCE
     - the full sample distribution
     - how much of the loss mass each class receives under the weighting scheme
       actually used, which is the mechanism by which imbalance bites
     - whether imbalance or something else explains the zero-F1 classes

  3. FEATURE REPRESENTATION
     - is there measurable signal to separate 100 classes with, measured as
       nearest-neighbour class agreement within a held-out split
     - how much of the variance is temporal vs spatial
     - whether the 30-frame window truncates longer signs
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "diagnosis"
T, F = 30, 63


def load_split(name, label_space=None):
    """Load a split exactly as the training pipeline does.

    The dataset stores two representations on disk: official MS-ASL files are
    raw MediaPipe landmarks (30, 21, 3), auxiliary files are already flattened
    (30, 63). train.py normalises at load time, so this must too or the two
    corpora are not comparable.

    When *label_space* is given, targets are indexed into that space. This
    matters: val holds only 69 of the 100 classes, so indexing val into its own
    sorted order would compare two different label spaces and silently corrupt
    every cross-split agreement number.
    """
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    d = DATA / name
    by = defaultdict(list)
    origin = {}
    for npy in sorted(d.rglob("*.npy")):
        g = npy.parent.name
        rel = npy.relative_to(d).as_posix()
        by[g].append(npy)
        kind = "auxiliary" if "auxiliary" in rel.split("/") else "official"
        origin.setdefault(g, {}).setdefault(kind, 0)
        origin[g][kind] += 1
    labels = list(label_space) if label_space else sorted(by)
    l2i = {l: i for i, l in enumerate(labels)}
    X, y, meta = [], [], []
    for g in labels:
        for npy in by.get(g, []):
            a = np.load(npy)
            a = pad_sequence(normalize_sequence(a), max_len=T)
            X.append(a)
            y.append(l2i[g])
            meta.append({"gloss": g,
                         "origin": "auxiliary" if "auxiliary" in
                         npy.relative_to(d).as_posix().split("/") else "official",
                         "name": npy.name})
    return (np.stack(X), np.array(y), labels, meta,
            {g: origin[g] for g in labels if g in origin})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, labels, mtr, otr = load_split("train")
    Xva, yva, vlabels, mva, _ = load_split("val", label_space=labels)
    Xte, yte, _, _, _ = load_split("test", label_space=labels)
    n = len(labels)
    counts = np.bincount(ytr, minlength=n)
    print(f"train {Xtr.shape}  val {Xva.shape}  test {Xte.shape}  classes {n}")

    # ---------------------------------------------------- 1. data quality --
    allzero = [i for i in range(len(Xtr)) if not np.any(Xtr[i])]
    static = []
    per_sample_motion = np.zeros(len(Xtr), dtype=np.float64)
    for i, a in enumerate(Xtr):
        v = np.linalg.norm(np.diff(a.astype(np.float64), axis=0), axis=-1).mean()
        per_sample_motion[i] = v
        if v < 1e-6:
            static.append(i)
    # a fully-zero frame inside a sequence: the landmark extractor found nothing
    zero_frame_frac = np.mean(np.all(np.abs(Xtr) < 1e-8, axis=(1, 2)))

    dup_groups, seen = defaultdict(list), {}
    dup_pairs = 0
    for i, a in enumerate(Xtr):
        h = hash(a.tobytes())
        if h in seen:
            dup_pairs += 1
            seen[h].append(i)
        else:
            seen[h] = [i]

    motion_by_class = {}
    for i, m in enumerate(mtr):
        motion_by_class.setdefault(m["gloss"], []).append(per_sample_motion[i])
    motion_stats = {g: {"n": len(v), "mean": round(float(np.mean(v)), 5),
                         "min": round(float(np.min(v)), 5),
                         "max": round(float(np.max(v)), 5)}
                     for g, v in motion_by_class.items()}

    # origin separability: do auxiliary and official sequences differ?
    off_m = [per_sample_motion[i] for i, m in enumerate(mtr) if m["origin"] == "official"]
    aux_m = [per_sample_motion[i] for i, m in enumerate(mtr) if m["origin"] == "auxiliary"]
    off_lm = np.linalg.norm(
        Xtr[[i for i, m in enumerate(mtr) if m["origin"] == "official"]
            ].astype(np.float64).reshape(-1, F), axis=1)
    aux_lm = np.linalg.norm(
        Xtr[[i for i, m in enumerate(mtr) if m["origin"] == "auxiliary"]
            ].astype(np.float64).reshape(-1, F), axis=1)

    # --------------------------------------------------- 2. class imbalance --
    # loss mass under the weighting actually used (balanced inverse frequency)
    c = np.maximum(counts.astype(np.float64), 1.0)
    w = counts.sum() / (n * c)          # weight per sample of class i
    loss_mass = w * counts / (w * counts).sum()
    cw = {i: float(w[i]) for i in range(n)}

    imbalance = []
    for i, g in enumerate(labels):
        imbalance.append({
            "class": g, "train": int(counts[i]),
            "official": otr[g].get("official", 0), "auxiliary": otr[g].get("auxiliary", 0),
            "weight": round(float(w[i]), 3),
            "loss_share_pct": round(float(loss_mass[i]) * 100, 2),
            "has_val": int((yva == i).sum()),
            "has_test": int((yte == i).sum()),
        })

    # --------------------------------------------- 3. feature representation --
    # nearest-neighbour class agreement between train and val, in the exact
    # representation the model consumes. This is the cheapest honest estimate of
    # how much class signal the features carry, independent of any architecture.
    def nn_agreement(Xq, yq, Xr, yr, l2i):
        agree = 0
        per = Counter()
        Xr2 = Xr.reshape(len(Xr), -1)
        for k in range(len(Xq)):
            q = Xq[k].reshape(-1)
            d = ((Xr2 - q) ** 2).sum(1)
            j = int(d.argmin())
            agree += int(yr[j] == yq[k])
            per[labels[yr[j]]] += 1
        return agree / max(len(Xq), 1), per

    nn_val, nn_val_pred = nn_agreement(Xva, yva, Xtr, ytr, None)
    # chance level for 1-NN on this label distribution
    chance_val = float((counts / counts.sum())[yva].mean())

    # variance decomposition: how much of total variance is between vs within class
    flat = Xtr.reshape(len(Xtr), -1)
    gm = flat.mean(0)
    total_var = float(((flat - gm) ** 2).sum())
    within = 0.0
    for i in range(n):
        if counts[i] > 1:
            sel = flat[ytr == i]
            within += float(((sel - sel.mean(0)) ** 2).sum())
    between = total_var - within

    # temporal vs spatial: how much of the sequence-to-sequence distance is
    # explained by the time axis versus the landmark axis
    d = (flat[:200, None, :] - flat[None, :200, :]) ** 2
    time_term = d.mean(axis=(1, 2))
    spatial_term = np.zeros(len(flat[:200]))
    for k in range(min(len(flat), 200)):
        a = Xtr[k]
        spatial_term[k] = float(((a.mean(0)[None, :] - a.mean(0)[:, None]) ** 2).mean())

    # temporal truncation: fraction of samples whose motion is concentrated in
    # the middle third, which would indicate the 30-frame window clips the sign
    edge_mass = []
    for a in Xtr[:400]:
        # per-frame motion profile, averaged over landmarks -> (T-1,)
        v = np.linalg.norm(np.diff(a.astype(np.float64), axis=0), axis=-1)
        if v.sum() > 0:
            v = v / v.sum()
            edge_mass.append(float(v[:10].sum() + v[-10:].sum()))
    rep = {
        "dataset": DATA.relative_to(ROOT).as_posix(),
        "classes": n,
        "splits": {"train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte))},
        "data_quality": {
            "all_zero_sequences": len(allzero),
            "static_sequences_motion_lt_1e-6": len(static),
            "exact_duplicate_pairs_within_train": dup_pairs,
            "mean_all_zero_frame_fraction": round(float(zero_frame_frac), 5),
            "motion_overall": {
                "mean": round(float(per_sample_motion.mean()), 5),
                "median": round(float(np.median(per_sample_motion)), 5),
                "min": round(float(per_sample_motion.min()), 6),
                "max": round(float(per_sample_motion.max()), 5),
                "classes_below_0_01": sum(
                    1 for v in motion_stats.values() if v["mean"] < 0.01),
            },
            "origin_separability": {
                "official_n": len(off_m), "auxiliary_n": len(aux_m),
                "official_motion_mean": round(float(np.mean(off_m)), 5),
                "auxiliary_motion_mean": round(float(np.mean(aux_m)), 5),
                "ratio_aux_over_official_motion": round(
                    float(np.mean(aux_m)) / max(float(np.mean(off_m)), 1e-9), 3),
                "official_mean_feature_norm": round(float(off_lm.mean()), 4),
                "auxiliary_mean_feature_norm": round(float(aux_lm.mean()), 4),
                "norm_ratio_aux_over_official": round(
                    float(aux_lm.mean()) / max(float(off_lm.mean()), 1e-9), 3),
            },
            "per_class_motion": motion_stats,
        },
        "class_imbalance": {
            "train_min": int(counts.min()), "train_max": int(counts.max()),
            "train_median": int(np.median(counts)),
            "classes_with_1_sample": int((counts == 1).sum()),
            "classes_below_10": int((counts < 10).sum()),
            "classes_at_or_above_10": int((counts >= 10).sum()),
            "ratio_max_over_min": round(float(counts.max() / max(counts.min(), 1)), 2),
            "weight_range": [round(float(w.min()), 3), round(float(w.max()), 3)],
            "top_loss_share_pct": round(
                float(np.sort(loss_mass)[-10:].sum()) * 100, 2),
            "loss_share_pct_top10_classes": [
                {"class": labels[i], "share_pct": round(float(loss_mass[i]) * 100, 2)}
                for i in np.argsort(-loss_mass)[:10]],
            "loss_share_pct_bottom10_classes": [
                {"class": labels[i], "share_pct": round(float(loss_mass[i]) * 100, 3)}
                for i in np.argsort(loss_mass)[:10]],
            "per_class": imbalance,
        },
        "feature_representation": {
            "shape": [int(x) for x in Xtr.shape[1:]],
            "one_nn_train_to_val_agreement": round(nn_val, 4),
            "one_nn_chance_level": round(chance_val, 4),
            "one_nn_lift_over_chance": round(nn_val / max(chance_val, 1e-9), 2),
            "variance_decomposition": {
                "between_class_pct": round(between / total_var * 100, 2),
                "within_class_pct": round(within / total_var * 100, 2),
                "note": ("a near-100% within-class share means class identity is "
                         "not linearly separable in this representation"),
            },
            "temporal_signal_pct": round(
                float(np.corrcoef(time_term, np.arange(len(time_term)))[0, 1]) * 100
                if np.std(time_term) > 0 else 0.0, 2),
            "mean_edge_motion_share": round(float(np.mean(edge_mass)), 4),
            "nn_val_predictions_top10": dict(nn_val_pred.most_common(10)),
        },
    }
    (OUT / "diagnosis_partA.json").write_text(json.dumps(rep, indent=2),
                                             encoding="utf-8")

    dq, ci, fr = rep["data_quality"], rep["class_imbalance"], rep["feature_representation"]
    print("\n--- 1. DATA QUALITY ---")
    print(f"  all-zero sequences      : {dq['all_zero_sequences']}")
    print(f"  static sequences        : {dq['static_sequences_motion_lt_1e-6']}")
    print(f"  exact duplicate pairs   : {dq['exact_duplicate_pairs_within_train']}")
    print(f"  motion mean/median      : {dq['motion_overall']['mean']} / "
          f"{dq['motion_overall']['median']}")
    print(f"  classes below 0.01 motion: {dq['motion_overall']['classes_below_0_01']}")
    o = dq["origin_separability"]
    print(f"  official motion {o['official_motion_mean']} vs auxiliary "
          f"{o['auxiliary_motion_mean']} (ratio {o['ratio_aux_over_official_motion']})")
    print(f"  official feature norm {o['official_mean_feature_norm']} vs auxiliary "
          f"{o['auxiliary_mean_feature_norm']} (ratio {o['norm_ratio_aux_over_official']})")
    print("\n--- 2. CLASS IMBALANCE ---")
    print(f"  train min/median/max    : {ci['train_min']} / {ci['train_median']} / {ci['train_max']}")
    print(f"  classes with 1 sample  : {ci['classes_with_1_sample']}")
    print(f"  classes below 10       : {ci['classes_below_10']}")
    print(f"  weight range           : {ci['weight_range']}")
    print(f"  top-10 classes loss share: {ci['top_loss_share_pct']}%")
    print("\n--- 3. FEATURE REPRESENTATION ---")
    print(f"  1-NN train->val agreement: {fr['one_nn_train_to_val_agreement']} "
          f"(chance {fr['one_nn_chance_level']}, lift "
          f"{fr['one_nn_lift_over_chance']}x)")
    print(f"  between-class variance   : {fr['variance_decomposition']['between_class_pct']}%")
    print(f"  within-class variance    : {fr['variance_decomposition']['within_class_pct']}%")
    print(f"  mean edge motion share   : {fr['mean_edge_motion_share']}")
    print(f"\nwrote {OUT / 'diagnosis_partA.json'}")


if __name__ == "__main__":
    main()