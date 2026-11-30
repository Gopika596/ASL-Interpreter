#!/usr/bin/env python
"""Generate signer-grouped cross-validation folds for WLASL-98 (no leakage).

- Groups by signer_id: every signer appears in exactly one fold's held-out set.
- Uses GroupKFold over usable samples.
- Reports, per fold: held-out signers, train/val sample counts, class coverage,
  classes present/missing in train and in val, and per-class support.
- No random sample-level splits. Deterministic given fixed ordering.

Phase 1: generates fold specs/manifests only; no training.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl98_experimental"


def load_samples(data_dir: Path):
    path = data_dir / "samples_verified.jsonl"
    samples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def coverage_report(samples_subset, all_labels):
    by_class = Counter(s["label"] for s in samples_subset)
    signers = sorted({s["signer_id"] for s in samples_subset})
    present = sorted(by_class.keys())
    missing = sorted(set(all_labels) - set(present))
    return {
        "samples": len(samples_subset),
        "signers": len(signers),
        "signer_ids": signers,
        "classes_present": len(present),
        "classes_missing": missing,
        "classes_missing_count": len(missing),
        "per_class_samples": {l: int(by_class.get(l, 0)) for l in all_labels},
    }


def main():
    ap = argparse.ArgumentParser(description="Create signer-grouped CV folds for WLASL-98")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    samples = load_samples(args.data_dir)
    if not samples:
        raise SystemExit(f"no samples found in {args.data_dir / 'samples_verified.jsonl'}")
    label_info = json.loads((args.data_dir / "label_mapping.json").read_text(encoding="utf-8"))
    labels = label_info["labels"]
    l2i = {l: i for i, l in enumerate(labels)}
    for s in samples:
        s["label_index"] = l2i[s["label"]]

    ordered = sorted(samples, key=lambda s: (s["signer_id"], s["label"], s["video_id"]))
    groups = [s["signer_id"] for s in ordered]
    unique_signers = len(set(groups))
    chosen_k = min(args.k, unique_signers)
    if chosen_k < 2:
        raise SystemExit("need at least 2 signer groups for CV")

    gkf = GroupKFold(n_splits=chosen_k)
    X = np.zeros(len(ordered))
    y = np.array([s["label_index"] for s in ordered])

    fold_summaries = []
    per_fold_files = []
    fold_dir = args.data_dir / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for fold_i, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups)):
        train = [ordered[i] for i in train_idx]
        val = [ordered[i] for i in val_idx]
        train_rep = coverage_report(train, labels)
        val_rep = coverage_report(val, labels)
        tr_s = set(train_rep["signer_ids"])
        va_s = set(val_rep["signer_ids"])
        inter = sorted(tr_s & va_s)
        scorable = sorted([l for l in labels if train_rep["per_class_samples"][l] > 0 and val_rep["per_class_samples"][l] > 0])

        tr_path = fold_dir / f"fold_{fold_i}_train.jsonl"
        va_path = fold_dir / f"fold_{fold_i}_val.jsonl"
        for pth, items in ((tr_path, train), (va_path, val)):
            with pth.open("w", encoding="utf-8") as fp:
                for s in items:
                    fp.write(json.dumps({
                        "path": s["path"], "label": s["label"], "label_index": s["label_index"],
                        "video_id": s["video_id"], "signer_id": s["signer_id"], "sha256": s.get("sha256"),
                    }, ensure_ascii=False) + "\n")

        per_fold_files.append({
            "fold": fold_i,
            "train_file": tr_path.relative_to(ROOT).as_posix(),
            "val_file": va_path.relative_to(ROOT).as_posix(),
            "train_samples": len(train), "val_samples": len(val),
        })
        fold_summaries.append({
            "fold": fold_i,
            "train": train_rep,
            "val": val_rep,
            "signer_disjoint": len(inter) == 0,
            "signer_intersection": inter,
            "scorable_classes": scorable,
            "scorable_classes_count": len(scorable),
        })

    all_disjoint = all(f["signer_disjoint"] and not f["signer_intersection"] for f in fold_summaries)
    coverage_summary = {
        "folds": chosen_k,
        "all_folds_signer_disjoint": all_disjoint,
        "min_val_classes_present": min(f["val"]["classes_present"] for f in fold_summaries),
        "max_val_classes_present": max(f["val"]["classes_present"] for f in fold_summaries),
        "min_val_samples": min(f["val"]["samples"] for f in fold_summaries),
        "max_val_samples": max(f["val"]["samples"] for f in fold_summaries),
        "min_scorable_classes": min(f["scorable_classes_count"] for f in fold_summaries),
        "max_scorable_classes": max(f["scorable_classes_count"] for f in fold_summaries),
        "folds_with_full_class_coverage_in_val": sum(1 for f in fold_summaries if f["val"]["classes_missing_count"] == 0),
    }

    report = {
        "experiment": "wlasl98_experimental",
        "method": "GroupKFold",
        "group_key": "signer_id",
        "k_requested": args.k,
        "k_used": chosen_k,
        "seed": args.seed,
        "total_samples": len(samples),
        "total_signers": unique_signers,
        "num_classes": len(labels),
        "labels": labels,
        "coverage_summary": coverage_summary,
        "folds": fold_summaries,
        "fold_files": per_fold_files,
        "notes": [
            "No signer appears in both train and held-out fold when all_folds_signer_disjoint is true.",
            "Class coverage in val may be < num_classes due to cross-class signer overlap; metrics must be reported only over scorable/present classes per fold.",
            "No random sample-level splits used.",
        ],
    }
    out = args.data_dir / "cv_folds.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    compact = []
    for f in fold_summaries:
        compact.append({
            "fold": f["fold"],
            "train_samples": f["train"]["samples"], "train_signers": f["train"]["signers"],
            "train_classes": f["train"]["classes_present"],
            "val_samples": f["val"]["samples"], "val_signers": f["val"]["signers"],
            "val_classes_present": f["val"]["classes_present"],
            "val_classes_missing": f["val"]["classes_missing_count"],
            "scorable_classes": f["scorable_classes_count"],
            "signer_disjoint": f["signer_disjoint"],
        })
    (args.data_dir / "cv_folds_summary.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")

    print(f"samples={len(samples)} signers={unique_signers} classes={len(labels)} k={chosen_k}")
    print(f"all_signer_disjoint={all_disjoint}")
    for c in compact:
        print(f" fold {c['fold']}: train n={c['train_samples']} s={c['train_signers']} cls={c['train_classes']} | "
              f"val n={c['val_samples']} s={c['val_signers']} cls_present={c['val_classes_present']} "
              f"missing={c['val_classes_missing']} scorable={c['scorable_classes']} disjoint={c['signer_disjoint']}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
