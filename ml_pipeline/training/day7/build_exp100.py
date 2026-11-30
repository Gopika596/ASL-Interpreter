#!/usr/bin/env python
"""Build the 95-class coverage dataset.

Task 3 of Day 7 asks for the 100-class milestone. The audit shows 5 classes
(NURSE, PLEASE, RIGHT, WATER, WHO) have ZERO verified training sequences, so a
genuine 100-output model cannot be trained without fabricating or mislabelling
examples. This dataset therefore covers the 95 classes that DO have at least
one verified sequence.

This is a VOCABULABILITY experiment, not a recognition model: 64 of the 95
classes sit below the >=10 verified-training-example floor and 27 have no
independent validation or test example at all. Per-class support is recorded in
the manifest so that limitation is visible in the data, not buried in prose.

Nothing is duplicated or synthesised to raise any class count.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
AUDIT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28" / "final_dataset_audit.json"
FEAS = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100" / "feasibility.json"
OUT = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
SPLITS = ("train", "val", "test")
MIN_TRAIN_RECOGNITION = 10


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    feas = json.loads(FEAS.read_text(encoding="utf-8"))
    classes = sorted(feas["question_2_vocabulary_coverage_vs_recognition_capability"]
                     ["all_100_labels_available"] and
                     [c["gloss"] for c in feas["per_class"]
                      if c["verified_train_total"] >= 1])
    by_gloss = {c["gloss"]: c for c in audit["classes"]}
    excluded = sorted({c["gloss"] for c in audit["classes"]} - set(classes))

    if OUT.exists():
        shutil.rmtree(OUT)
    counts, aux_used = {s: {} for s in SPLITS}, []
    for s in SPLITS:
        for g in classes:
            src = MSASL / s / g
            n = 0
            if src.is_dir():
                for f in sorted(src.glob("*.npy")):
                    link(f, OUT / s / "official" / g / f.name)
                    n += 1
            counts[s][g] = n
    for g in classes:
        for it in by_gloss[g]["aux_provenance"]:
            p = it.get("path")
            if not p or not (PROJECT_ROOT / p).is_file():
                continue
            link(PROJECT_ROOT / p, OUT / "train" / "auxiliary" / g / Path(p).name)
            counts["train"][g] += 1
            aux_used.append({"gloss": g, "source": it.get("source"),
                             "sprint": it.get("sprint")})

    train_tot = {g: counts["train"][g] for g in classes}
    sparse = sorted(g for g in classes if train_tot[g] < MIN_TRAIN_RECOGNITION)
    no_eval = sorted(g for g in classes
                     if counts["val"][g] == 0 or counts["test"][g] == 0)
    no_val = sorted(g for g in classes if counts["val"][g] == 0)
    no_test = sorted(g for g in classes if counts["test"][g] == 0)

    manifest = {
        "experiment": "exp_100_coverage",
        "what_this_is": ("A VOCABULABILITY experiment: a model whose output layer "
                         "can emit 95 of the project's 100 target labels. It is NOT "
                         "a recognition model and does not replace exp_28."),
        "num_classes": len(classes),
        "classes": classes,
        "class_order": "alphabetical",
        "excluded_classes_zero_verified_data": excluded,
        "exclusion_reason": ("these classes have ZERO verified training sequences; "
                             "fabricating or mislabelling examples to include them "
                             "was rejected"),
        "split_design": "identical to exp_28: official MS-ASL val/test for "
                        "selection and evaluation, auxiliary data for fitting only",
        "split_counts": {s: sum(counts[s].values()) for s in SPLITS},
        "per_class_counts": counts,
        "auxiliary_count": len(aux_used),
        "auxiliary_by_source": dict(Counter(a["source"] for a in aux_used).most_common()),
        "capability_warning": {
            "min_verified_train_for_recognition": MIN_TRAIN_RECOGNITION,
            "classes_below_recognition_floor": len(sparse),
            "sparse_classes": sparse,
            "classes_without_validation_example": len(no_val),
            "classes_without_validation": no_val,
            "classes_without_test_example": len(no_test),
            "classes_without_test": no_test,
            "classes_with_neither_val_nor_test": len(no_eval),
        },
        "no_fabrication": ("no class count was raised by duplication or synthesis; "
                           "train counts equal the number of distinct verified files"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100"
     / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"classes            : {len(classes)} (excluded {len(excluded)}: {excluded})")
    for s in SPLITS:
        print(f"  {s:<5}: {manifest['split_counts'][s]}")
    w = manifest["capability_warning"]
    print(f"  below recognition floor : {w['classes_below_recognition_floor']}")
    print(f"  without val example     : {w['classes_without_validation_example']}")
    print(f"  without test example    : {w['classes_without_test_example']}")
    print(f"  with neither            : {w['classes_with_neither_val_nor_test']}")
    print(f"\n{'CLASS':<12}{'TRAIN':>7}{'VAL':>5}{'TEST':>6}  {'FLOOR':<8}")
    for g in classes:
        floor = "ok" if train_tot[g] >= MIN_TRAIN_RECOGNITION else "SPARSE"
        print(f"{g:<12}{train_tot[g]:>7}{counts['val'][g]:>5}{counts['test'][g]:>6}  {floor}")
    print(f"\nwrote {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
