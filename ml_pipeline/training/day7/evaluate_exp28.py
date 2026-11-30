#!/usr/bin/env python
"""Evaluate the validation-selected exp_28 model on the official test split.

Refuses to run unless selected_config.json exists, so the test split cannot be
read before model selection is complete.

Reports, and keeps separate:
  * 28-class metrics over the official MS-ASL test split
  * the same model restricted to exp_24's 24 classes on the identical test
    samples -- the only genuinely comparable cross-experiment number
  * per-class precision/recall/F1 and support
  * the confusion matrix
  * bootstrap confidence intervals on the headline metrics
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_28"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28"
SELECTED = OUT / "selected_config.json"
SWEEP = OUT / "sweep_results.json"
EXP24_LABELS = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "word_labels.json"
T = 30


def load_split(name):
    d = DATA / name
    by = {}
    for npy in sorted(d.rglob("*.npy")):
        by.setdefault(npy.parent.name, []).append(npy)
    labels = sorted(by)
    l2i = {l: i for i, l in enumerate(labels)}
    X, y, files = [], [], []
    for g in labels:
        for npy in by[g]:
            seq = np.load(npy)
            if seq.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(seq), max_len=T))
            y.append(l2i[g])
            files.append(f"{name}/{npy.relative_to(d).as_posix()}")
    return np.stack(X).astype(np.float32), np.array(y, np.int64), labels, files


def bootstrap(y, p, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    acc, mac, wei = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], p[idx]
        acc.append(float((yb == pb).mean()))
        mac.append(float(f1_score(yb, pb, average="macro", zero_division=0)))
        wei.append(float(f1_score(yb, pb, average="weighted", zero_division=0)))
    def ci(v):
        a = np.array(v)
        return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"accuracy": ci(acc), "macro_f1": ci(mac), "weighted_f1": ci(wei),
            "n_bootstrap": n_boot}


def metrics(y, p, labels, idxs=None):
    idxs = list(range(len(labels))) if idxs is None else idxs
    acc = float(accuracy_score(y, p))
    mp, mr, mf, _ = precision_recall_fscore_support(
        y, p, labels=idxs, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(
        y, p, labels=idxs, average="weighted", zero_division=0)
    return acc, float(mf), float(wf), float(mp), float(mr), float(wp), float(wr)


def main():
    ap = argparse.ArgumentParser(description="Evaluate exp_28 on test (once)")
    ap.add_argument("--seed", type=int, default=None,
                    help="evaluate a single seed; default evaluates all")
    args = ap.parse_args()

    if not SELECTED.is_file():
        raise SystemExit("selected_config.json missing: selection must finish first")
    sel = json.loads(SELECTED.read_text(encoding="utf-8"))
    name = sel["selected_config"]

    X, y, labels, files = load_split("test")
    n = len(labels)
    ckpts = sel["checkpoints"]
    seeds = ([args.seed] if args.seed is not None
             else sorted(int(k[1:]) for k in ckpts))

    per_seed = []
    for sd in seeds:
        p = PROJECT_ROOT / ckpts[f"s{sd}"]
        m = models.load_model(p)
        if m.output_shape[-1] != n:
            raise SystemExit("model/data class mismatch")
        yp = m.predict(X, batch_size=256, verbose=0).argmax(1)
        a, mf, wf, mp, mr, wp, wr = metrics(y, yp, labels)
        per_seed.append({
            "seed": sd, "checkpoint": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "accuracy": round(a, 4), "macro_f1": round(mf, 4), "weighted_f1": round(wf, 4),
            "macro_precision": round(mp, 4), "macro_recall": round(mr, 4),
            "weighted_precision": round(wp, 4), "weighted_recall": round(wr, 4),
            "predictions": yp.tolist(),
        })
        print(f"seed {sd}: acc={a:.4f} macroF1={mf:.4f} wF1={wf:.4f}")

    agg = {k: round(float(np.mean([s[k] for s in per_seed])), 4)
           for k in ("accuracy", "macro_f1", "weighted_f1", "macro_precision",
                     "macro_recall", "weighted_precision", "weighted_recall")}
    sd_ = {k: round(float(np.std([s[k] for s in per_seed])), 4)
           for k in ("accuracy", "macro_f1", "weighted_f1")}

    yp = np.array(per_seed[0]["predictions"])
    ci = bootstrap(y, yp)
    pr, rc, f1, sup = precision_recall_fscore_support(
        y, yp, labels=list(range(n)), average=None, zero_division=0)
    cm = confusion_matrix(y, yp, labels=list(range(n)))
    per_class = []
    for i, l in enumerate(labels):
        per_class.append({
            "class": l, "precision": round(float(pr[i]), 4),
            "recall": round(float(rc[i]), 4), "f1": round(float(f1[i]), 4),
            "support": int(sup[i]), "tp": int(cm[i, i]),
            "fp": int(cm[:, i].sum() - cm[i, i]), "fn": int(cm[i].sum() - cm[i, i]),
        })

    # exp_24-comparable subset: same test samples, 24 shared classes
    exp24 = None
    if EXP24_LABELS.is_file():
        shared = set(json.loads(EXP24_LABELS.read_text(encoding="utf-8"))) & set(labels)
        keep = sorted(shared)
        idxs = [labels.index(k) for k in keep]
        mask = np.isin(y, idxs)
        a2, mf2, wf2, _, _, _, _ = metrics(y[mask], yp[mask], labels, idxs)
        exp24 = {
            "note": ("same test samples exp_24 was scored on: the exp_24 test "
                     "samples whose true label is one of exp_24's classes"),
            "classes": len(keep), "samples": int(mask.sum()),
            "accuracy": round(a2, 4), "macro_f1": round(mf2, 4),
            "weighted_f1": round(wf2, 4),
        }

    res = {
        "experiment": "exp_28",
        "selected_config": name,
        "selection": sel["selection_metric"],
        "test_split": "official MS-ASL test, read once after selection",
        "num_classes": n, "test_samples": int(X.shape[0]), "classes": labels,
        "per_seed": per_seed,
        "headline": {**agg, "std_over_seeds": sd_, "bootstrap_95ci": ci},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "exp24_comparable_subset": exp24,
        "validation_of_selected": sel["validation_metrics"],
    }
    (OUT / "evaluation_results.json").write_text(json.dumps(res, indent=2),
                                                  encoding="utf-8")

    with open(OUT / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for l, r in zip(labels, cm):
            w.writerow([l] + [int(x) for x in r])

    sweep = json.loads(SWEEP.read_text(encoding="utf-8")) if SWEEP.is_file() else []
    with open(OUT / "curves_selected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "epoch", "train_loss", "train_accuracy",
                    "val_loss", "val_accuracy", "val_macro_f1", "val_weighted_f1", "lr"])
        for s in sweep:
            for sd in s["seeds"]:
                for e in sd["per_epoch"]:
                    w.writerow([s["config"]["name"], sd["seed"], e["epoch"],
                                e["train_loss"], e["train_accuracy"], e["val_loss"],
                                e["val_accuracy"], e["val_macro_f1"],
                                e["val_weighted_f1"], e["lr"]])
    with open(OUT / "curves_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "epoch", "val_macro_f1", "val_accuracy"])
        for s in sweep:
            for sd in s["seeds"]:
                for e in sd["per_epoch"]:
                    w.writerow([s["config"]["name"], sd["seed"], e["epoch"],
                                e["val_macro_f1"], e["val_accuracy"]])

    print(f"\nEXP_28 TEST (mean over {len(per_seed)} seeds)")
    print(f"  accuracy   {agg['accuracy']:.4f} +/- {sd_['accuracy']:.4f}  "
          f"95% CI {ci['accuracy']}")
    print(f"  macro F1   {agg['macro_f1']:.4f} +/- {sd_['macro_f1']:.4f}  "
          f"95% CI {ci['macro_f1']}")
    print(f"  weighted F1 {agg['weighted_f1']:.4f} +/- {sd_['weighted_f1']:.4f}  "
          f"95% CI {ci['weighted_f1']}")
    print(f"\n  val macroF1 {sel['validation_metrics']['macro_f1_mean']:.4f} "
          f"gap {sel['validation_metrics']['generalization_gap_mean']:+.4f}")
    if exp24:
        print(f"\n  exp_24-comparable ({exp24['samples']} samples, "
              f"{exp24['classes']} classes): acc={exp24['accuracy']:.4f} "
              f"macroF1={exp24['macro_f1']:.4f} wF1={exp24['weighted_f1']:.4f}")
    print(f"\n{'CLASS':<12}{'P':>7}{'R':>7}{'F1':>7}{'SUP':>5}{'TP':>4}{'FP':>4}{'FN':>4}")
    for r in per_class:
        print(f"{r['class']:<12}{r['precision']:>7.3f}{r['recall']:>7.3f}"
              f"{r['f1']:>7.3f}{r['support']:>5}{r['tp']:>4}{r['fp']:>4}{r['fn']:>4}")
    print(f"\nwrote {OUT / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
