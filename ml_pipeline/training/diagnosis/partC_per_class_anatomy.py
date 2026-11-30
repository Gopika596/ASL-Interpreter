#!/usr/bin/env python
"""Experiment 1 diagnosis, part C: per-class learning anatomy.

Read-only. Answers, per class and per mechanism:

  * how many distinct SIGNERS the training data actually covers, which is a
    harder limit than sample count for sign recognition
  * how much of each class is official MS-ASL versus auxiliary WLASL, and
    whether a domain classifier can separate the two
  * the relationship between train count, signer count and test F1, which
    tells us whether "more samples" is even the right lever
  * where the test mass of the measurable classes actually goes, i.e. which
    classes act as attractors for the errors
  * the same measurement on the 99-class predecessor, to separate what the
    100th class changed from what was already broken
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
MSASL_PROC = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
READINESS = ROOT / "ml_pipeline" / "models" / "five_classes" / "readiness_audit.json"
MODELS99 = ROOT / "ml_pipeline" / "models" / "exp_99"
MODELS100 = ROOT / "ml_pipeline" / "models" / "final100"
OUT = ROOT / "ml_pipeline" / "models" / "diagnosis"
T, F = 30, 63


def load_split(name, label_space):
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    d = DATA / name
    by = defaultdict(list)
    for npy in sorted(d.rglob("*.npy")):
        by[npy.parent.name].append(npy)
    l2i = {l: i for i, l in enumerate(label_space)}
    X, y, kind = [], [], []
    for g in label_space:
        for npy in by.get(g, []):
            s = np.load(npy)
            if s.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(s), max_len=T))
            y.append(l2i[g])
            kind.append("auxiliary" if "auxiliary" in npy.as_posix() else "official")
    return np.stack(X), np.array(y), kind


def per_class_anatomy(ev, labels):
    cm = np.array(ev["confusion_matrix"])
    pc = {c["class"]: c for c in ev["per_class"]}
    man = json.loads((MANIFEST).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in man["records"]}
    aud = {c["gloss"]: c for c in
           json.loads(READINESS.read_text(encoding="utf-8"))["classes"]}

    rows = []
    for i, g in enumerate(labels):
        tr_files = sorted((DATA / "train").rglob(f"*/{g}/*.npy"))
        official_ids, aux_rows = [], []
        for p in tr_files:
            if "auxiliary" in p.parts:
                aux_rows.append({"file": p.name,
                                 "source": _aux_source(g, p.name, aud)})
            else:
                official_ids.append(p.stem)
        signers = {by_id[s]["signer_id"] for s in official_ids if s in by_id}
        signers.discard(None)
        videos = {by_id[s]["url"] for s in official_ids if s in by_id}
        src = Counter(a["source"] for a in aux_rows)
        support = int(cm[i].sum())
        correct = int(cm[i, i])
        wrong = {labels[j]: int(cm[i, j]) for j in range(len(labels)) if j != i and cm[i, j]}
        rows.append({
            "class": g,
            "train_total": len(tr_files),
            "train_official": len(official_ids),
            "train_auxiliary": len(aux_rows),
            "aux_sources": dict(src.most_common()),
            "distinct_signers": len(signers),
            "distinct_videos": len(videos),
            "val_support": pc[g]["support"] and int((cm[i].sum() > 0)) and None,
            "test_support": support,
            "test_correct": correct,
            "test_f1": pc[g]["f1"],
            "measurable": pc[g]["measurable"],
            "f1_equals_zero": pc[g]["f1"] == 0.0,
            "top_wrong_targets": dict(sorted(wrong.items(), key=lambda kv: -kv[1])[:3]),
            "miss_rate": round(1 - correct / support, 4) if support else None,
        })
    for r in rows:
        r.pop("val_support")
    return rows


def _aux_source(gloss, fname, aud):
    stem = Path(fname).stem
    for it in aud.get(gloss, {}).get("provenance", []):
        if Path(it.get("path", "")).name and it["path"].split("/")[-1] in stem:
            return it.get("source")
    return stem.split("_")[2] if len(stem.split("_")) > 2 else "unknown"


def correlation(rows, key):
    x = np.array([r[key] for r in rows], dtype=np.float64)
    f1 = np.array([r["test_f1"] for r in rows], dtype=np.float64)
    sup = np.array([max(r["test_support"], 0) for r in rows], dtype=np.float64)
    out = {}
    for name, mask in (("all_classes", np.ones(len(rows), bool)),
                       ("classes_with_test_support", sup > 0),
                       ("measurable_classes", np.array([r["measurable"] for r in rows]))):
        if mask.sum() < 3:
            continue
        xx, yy = x[mask], f1[mask]
        out[name] = {
            "n": int(mask.sum()),
            "pearson_r": round(float(np.corrcoef(xx, yy)[0, 1]), 3)
            if np.std(xx) > 0 and np.std(yy) > 0 else None,
        }
    return out


def mass_flow(ev, labels):
    cm = np.array(ev["confusion_matrix"])
    diag = np.diag(cm)
    flow = []
    for i, g in enumerate(labels):
        support = int(cm[i].sum())
        if support == 0:
            continue
        lost = int(cm[i].sum() - diag[i])
        flow.append({"class": g, "support": support, "correct": int(diag[i]), "lost": lost,
                     "lost_share": round(lost / support, 4),
                     "to": {labels[j]: int(cm[i, j]) for j in range(len(labels))
                            if j != i and cm[i, j]}})
    flow.sort(key=lambda r: -r["lost"])
    return {
        "total_test_mass_lost": int(cm.sum() - diag.sum()),
        "classes_losing_all_their_mass": [r["class"] for r in flow if r["correct"] == 0],
        "worst_mass_loss": flow[:20],
    }


def domain_shift(Xtr, ytr, kind):
    """Can a linear probe tell auxiliary from official? High AUC == real shift."""
    off = np.array([k == "official" for k in kind])
    aux = ~off
    flat = Xtr.reshape(len(Xtr), -1)
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    Z = (flat - mu) / sd
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(Z))
    half = len(Z) // 2
    tr, te = idx[:half], idx[half:]
    try:
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Z[tr], aux[tr])
        p = clf.predict_proba(Z[te])[:, 1]
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(aux[te], p))
        acc = float(((p > 0.5).astype(int) == aux[te]).mean())
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}
    return {"auc": round(auc, 4), "accuracy": round(acc, 4),
            "n_official": int(off.sum()), "n_auxiliary": int(aux.sum())}


def compare_99_vs_100():
    out = {}
    for tag, d in (("exp_99", MODELS99), ("final100", MODELS100)):
        f = d / "evaluation_results.json"
        if not f.is_file():
            continue
        ev = json.loads(f.read_text(encoding="utf-8"))
        pc = ev["per_class"]
        out[tag] = {
            "vocabulary": ev["vocabulary_size"],
            "test_samples": ev["test_samples"],
            "accuracy_all": ev["COVERAGE_measure"]["accuracy_mean"],
            "macro_f1_all": ev["COVERAGE_measure"]["macro_f1_mean"],
            "measurable_classes": ev["RECOGNITION_measure_measurable_subset"]["classes"],
            "measurable_accuracy":
                ev["RECOGNITION_measure_measurable_subset"]["accuracy"],
            "measurable_macro_f1":
                ev["RECOGNITION_measure_measurable_subset"]["macro_f1"],
            "zero_f1_classes": sum(1 for c in pc if c["f1"] == 0.0),
            "selected_config": json.loads(
                (d / "selected_config.json").read_text(encoding="utf-8"))["selected_config"],
            "val_macro_f1_mean": json.loads(
                (d / "selected_config.json").read_text(encoding="utf-8"))[
                    "validation_metrics"]["macro_f1_measurable_mean"],
        }
    # did the 29 shared measurable classes move?
    f99 = MODELS99 / "evaluation_results.json"
    f100 = MODELS100 / "evaluation_results.json"
    if f99.is_file() and f100.is_file():
        a = {c["class"]: c for c in json.loads(f99.read_text())["per_class"]}
        b = {c["class"]: c for c in json.loads(f100.read_text())["per_class"]}
        shared = sorted(set(a) & set(b))
        moved = []
        for g in shared:
            ca = int(a[g]["support"])
            if ca == 0:
                continue
            moved.append({"class": g, "support": ca,
                          "f1_99": a[g]["f1"], "f1_100": b[g]["f1"]})
        out["shared_class_delta"] = {
            "n": len(moved),
            "f1_worse_in_100": sum(1 for m in moved if m["f1_100"] < m["f1_99"]),
            "f1_better_in_100": sum(1 for m in moved if m["f1_100"] > m["f1_99"]),
            "largest_drops": sorted(
                [m for m in moved if m["f1_100"] < m["f1_99"]],
                key=lambda m: m["f1_100"] - m["f1_99"])[:12],
        }
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = json.loads((MODELS100 / "evaluation_results.json").read_text(encoding="utf-8"))
    labels = ev["label_mapping"]
    Xtr, ytr, kind = load_split("train", labels)
    rows = per_class_anatomy(ev, labels)
    by = {r["class"]: r for r in rows}

    rep = {
        "per_class": rows,
        "counts": {
            "classes_with_1_train": sum(1 for r in rows if r["train_total"] == 1),
            "classes_with_lt_10_train": sum(1 for r in rows if r["train_total"] < 10),
            "classes_with_zero_official_train": sum(
                1 for r in rows if r["train_official"] == 0),
            "classes_with_le_2_signers": sum(1 for r in rows if r["distinct_signers"] <= 2),
            "classes_with_zero_signers": sum(1 for r in rows if r["distinct_signers"] == 0),
            "classes_with_zero_test_support": sum(
                1 for r in rows if r["test_support"] == 0),
        },
        "train_count_vs_test_f1": correlation(rows, "train_total"),
        "signer_count_vs_test_f1": correlation(rows, "distinct_signers"),
        "official_train_count_vs_test_f1": correlation(rows, "train_official"),
        "mass_flow": mass_flow(ev, labels),
        "domain_shift_probe": domain_shift(Xtr, ytr, kind),
        "exp99_vs_final100": compare_99_vs_100(),
    }
    (OUT / "diagnosis_partC.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    c = rep["counts"]
    print("--- PER CLASS COUNTS ---")
    for k, v in c.items():
        print(f"  {k:<38} {v}")
    print("\n--- TRAIN COUNT vs TEST F1 ---")
    for k, v in rep["train_count_vs_test_f1"].items():
        print(f"  {k:<28} n={v['n']:<4} pearson r={v['pearson_r']}")
    print("--- SIGNER COUNT vs TEST F1 ---")
    for k, v in rep["signer_count_vs_test_f1"].items():
        print(f"  {k:<28} n={v['n']:<4} pearson r={v['pearson_r']}")
    print("\n--- MEASURABLE CLASSES WITH ZERO F1 (enough data, still failing) ---")
    for g in c and [r["class"] for r in rows if r["measurable"] and r["f1_equals_zero"]]:
        r = by[g]
        print(f"  {g:<12} train={r['train_total']:<3} signers={r['distinct_signers']:<3} "
              f"test={r['test_support']:<3} -> {r['top_wrong_targets']}")
    print("\n--- DOMAIN SHIFT PROBE (official vs auxiliary) ---")
    print(" ", rep["domain_shift_probe"])
    print("\n--- MASS FLOW ---")
    print(f"  total test mass lost: {rep['mass_flow']['total_test_mass_lost']}")
    for r in rep["mass_flow"]["worst_mass_loss"][:12]:
        print(f"  {r['class']:<12} support {r['support']:<3} correct {r['correct']:<3} "
              f"-> {dict(list(r['to'].items())[:3])}")
    print("\n--- exp99 vs final100 ---")
    print(json.dumps(rep["exp99_vs_final100"], indent=2)[:2600])
    print(f"\nwrote {OUT / 'diagnosis_partC.json'}")


if __name__ == "__main__":
    main()