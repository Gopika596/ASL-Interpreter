#!/usr/bin/env python
"""Day 4 Task 2 (part 2): evaluate the validation-selected model on the test set.

This is the ONLY place the official MS-ASL test split is read. It refuses to
run unless selected_config.json exists, which is written by train_exp24.py
after it has chosen a winner on validation data alone.

Writes to ml_pipeline/models/exp_24/:
  evaluation_results.json   headline + per-class + confusion matrix
  confusion_matrix.csv      raw counts
  curves_selected.csv       per-epoch train/val curves
  curves_comparison.csv     train/val curves for every swept config
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow.keras import models  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)

from app.ml.preprocessing import normalize_sequence, pad_sequence  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_24"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"
SELECTED = OUT_DIR / "selected_config.json"
SWEEP = OUT_DIR / "sweep_results.json"
EXP16_LABELS = OUT_DIR / "exp_16_labels.json"


def load_split(split_dir: Path):
    labels = sorted(c.name for c in split_dir.iterdir() if c.is_dir())
    label2idx = {l: i for i, l in enumerate(labels)}
    X, y, names = [], [], []
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        idx = label2idx[class_dir.name]
        for npy in sorted(class_dir.glob("*.npy")):
            seq = np.load(npy)
            if seq.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(seq), max_len=30))
            y.append(idx)
            names.append(f"{split_dir.name}/{class_dir.name}/{npy.name}")
    return (np.stack(X).astype(np.float32), np.array(y, dtype=np.int64),
            labels, names)


def main():
    if not SELECTED.is_file():
        raise SystemExit(
            "selected_config.json is missing. train_exp24.py must select a "
            "winner on validation data before the test split may be read."
        )
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    ckpt = Path(selected["checkpoint"])
    if not ckpt.is_file():
        raise SystemExit(f"selected checkpoint not found: {ckpt}")

    model = models.load_model(ckpt)

    X_test, y_test, labels, test_names = load_split(DATA_DIR / "test")
    n_classes = len(labels)
    if n_classes != model.output_shape[-1]:
        raise SystemExit(f"class count mismatch: data {n_classes} vs model "
                         f"{model.output_shape[-1]}")

    # The label list must match the alphabetical order the model was trained on.
    train_labels = selected.get("labels")
    if train_labels and list(train_labels) != list(labels):
        raise SystemExit("test label order does not match training label order")

    proba = model.predict(X_test, batch_size=256, verbose=0)
    y_pred = proba.argmax(axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0, labels=list(range(n_classes)))
    w_p, w_r, w_f, _ = precision_recall_fscore_support(
        y_test, y_pred, average="weighted", zero_division=0, labels=list(range(n_classes)))
    p, r, f, sup = precision_recall_fscore_support(
        y_test, y_pred, average=None, zero_division=0, labels=list(range(n_classes)))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(n_classes)))

    per_class = []
    for i, name in enumerate(labels):
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        per_class.append({
            "class": name, "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4),
            "support": int(sup[i]), "tp": tp, "fp": fp, "fn": fn,
        })

    # Top confusions, sorted by damage.
    confusions = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                confusions.append({
                    "true": labels[i], "predicted": labels[j], "count": int(cm[i, j]),
                    "share_of_true_class": round(cm[i, j] / max(cm[i].sum(), 1), 4),
                })
    confusions.sort(key=lambda d: (-d["count"], d["true"]))

    # Restricted comparison against exp_16: score only the test samples whose
    # true class is in Day 3's 16-class vocabulary, so the number is directly
    # comparable with exp_16's 66.20% on the same 71 samples.
    exp16_path = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_16" / "word_labels.json"
    exp16_block = None
    if exp16_path.is_file():
        exp16_labels = set(json.loads(exp16_path.read_text(encoding="utf-8")))
        mask = np.array([labels[t] in exp16_labels for t in y_test])
        yt, yp = y_test[mask], y_pred[mask]
        if yt.size:
            idxs = [i for i, l in enumerate(labels) if l in exp16_labels]
            exp16_block = {
                "note": ("scored on the exp_24 test samples whose TRUE label is one "
                         "of exp_16's classes; exp_16 itself scored the same 71 samples"),
                "samples": int(yt.size),
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "macro_f1": round(float(f1_score(yt, yp, average="macro",
                                                 zero_division=0,
                                                 labels=[labels.index(l) for l in
                                                         sorted(exp16_labels)])), 4),
                "weighted_f1": round(float(f1_score(yt, yp, average="weighted",
                                                    zero_division=0)), 4),
                "per_class_correct": {labels[int(t)]: int((yp == t).sum())
                                     for t in sorted(set(yt.tolist()))},
            }

    results = {
        "experiment": "exp_24",
        "selected_config": selected["selected_config"]["name"],
        "selection_metric": selected["selection_metric"],
        "checkpoint": str(ckpt.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "model_params": int(model.count_params()),
        "test_samples": int(X_test.shape[0]),
        "num_classes": n_classes,
        "classes": labels,
        "test_accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f), 4),
        "weighted_precision": round(float(w_p), 4),
        "weighted_recall": round(float(w_r), 4),
        "weighted_f1": round(float(w_f), 4),
        "top1_correct": int((y_pred == y_test).sum()),
        "top1_total": int(y_test.size),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "top_confusions": confusions[:20],
        "exp16_restricted_comparison": exp16_block,
        "validation_metrics_of_selected": selected["validation_metrics"],
    }

    (OUT_DIR / "evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    with open(OUT_DIR / "confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + labels)
        for i, name in enumerate(labels):
            w.writerow([name] + [int(x) for x in cm[i]])

    if SWEEP.is_file():
        sweep = json.loads(SWEEP.read_text(encoding="utf-8"))
        with open(OUT_DIR / "curves_comparison.csv", "w", newline="",
                  encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["config", "epoch", "train_loss", "train_accuracy",
                        "val_loss", "val_accuracy", "val_macro_f1", "val_weighted_f1",
                        "learning_rate"])
            for s in sweep:
                for e in s["per_epoch"]:
                    w.writerow([s["config"]["name"], e["epoch"], e["train_loss"],
                                e["train_accuracy"], e["val_loss"],
                                e["val_accuracy_sklearn"], e["val_macro_f1"],
                                e["val_weighted_f1"], e["lr"]])
        sel = [s for s in sweep if s["config"]["name"] == selected["selected_config"]["name"]]
        if sel:
            with open(OUT_DIR / "curves_selected.csv", "w", newline="",
                      encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["epoch", "train_loss", "train_accuracy", "val_loss",
                            "val_accuracy", "val_macro_f1", "val_weighted_f1",
                            "learning_rate"])
                for e in sel[0]["per_epoch"]:
                    w.writerow([e["epoch"], e["train_loss"], e["train_accuracy"],
                                e["val_loss"], e["val_accuracy_sklearn"],
                                e["val_macro_f1"], e["val_weighted_f1"], e["lr"]])

    print(f"selected config : {selected['selected_config']['name']}")
    print(f"params          : {model.count_params()}")
    print(f"test samples    : {X_test.shape[0]} across {n_classes} classes")
    print(f"\nTEST ACCURACY   : {acc:.4f}")
    print(f"MACRO F1        : {float(macro_f):.4f}")
    print(f"WEIGHTED F1     : {float(w_f):.4f}")
    print(f"macro P / R     : {float(macro_p):.4f} / {float(macro_r):.4f}")
    print(f"\nVAL (same model): acc={selected['validation_metrics']['accuracy']:.4f} "
          f"macroF1={selected['validation_metrics']['macro_f1']:.4f} "
          f"wF1={selected['validation_metrics']['weighted_f1']:.4f}")
    if exp16_block:
        print(f"\nexp_16-restricted subset ({exp16_block['samples']} samples): "
              f"acc={exp16_block['accuracy']:.4f} "
              f"macroF1={exp16_block['macro_f1']:.4f} "
              f"wF1={exp16_block['weighted_f1']:.4f}")
    print(f"\n{'CLASS':<12}{'P':>8}{'R':>8}{'F1':>8}{'SUP':>6}{'TP':>5}{'FP':>5}{'FN':>5}")
    for row in per_class:
        print(f"{row['class']:<12}{row['precision']:>8.3f}{row['recall']:>8.3f}"
              f"{row['f1']:>8.3f}{row['support']:>6}{row['tp']:>5}"
              f"{row['fp']:>5}{row['fn']:>5}")
    print("\ntop confusions:")
    for c in confusions[:10]:
        print(f"  {c['true']:<12} -> {c['predicted']:<12} {c['count']} "
              f"({c['share_of_true_class']:.0%} of true class)")
    print(f"\nwritten to {OUT_DIR}")


if __name__ == "__main__":
    main()
