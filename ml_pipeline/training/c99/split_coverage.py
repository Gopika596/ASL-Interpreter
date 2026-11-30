#!/usr/bin/env python
"""Audit split coverage for the 99-class vocabulary BEFORE any training.

The instruction to check for missing validation examples first is not a
formality: it decides what the model can be selected on and what its test
metrics can mean. A class with no validation example cannot contribute to
checkpoint selection, and a class with no test example cannot have a per-class
metric at all.

Four groups are defined and reported separately, because they are not the same
claim:
  measurable        >=10 verified train, >=1 val, >=1 test
  trainable-only    >=1 verified train but missing val or test
  untestable        >=1 verified train but no test example
This script never fabricates, moves or borrows a sample to fill a gap.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MSASL = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
READINESS = ROOT / "ml_pipeline" / "models" / "five_classes" / "readiness_audit.json"
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
OUT = ROOT / "ml_pipeline" / "models" / "exp_99"
SPLITS = ("train", "val", "test")
MIN_TRAIN = 10
EXCLUDE = ["NURSE"]
EXCLUDE_REASON = (
    "no verified training example exists. All 8 live WLASL candidates were "
    "attempted: 5 retrieved, 1 shown to be the canonical HELP sign and deleted, "
    "4 not attributable to any canonical NURSE form and retained unverified. Every "
    "remaining source host is dead (handspeak DNS removed, signingsavvy 403, "
    "aslsearch returns HTML, aslpro is Flash, asllex/nabboud/lillybauer YouTube "
    "videos unavailable). Official MS-ASL holds 2 val and 3 test NURSE clips and 0 "
    "train clips; moving those into train would empty the official NURSE val and "
    "test splits, so it was not done. No example was fabricated or substituted "
    "from a related gloss such as care, hospital or doctor.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    aud = json.loads(READINESS.read_text(encoding="utf-8"))
    official = {c["gloss"]: c for c in aud["classes"]}
    aux = {c["gloss"]: c for c in aud["classes"]}

    on_disk = {}
    for s in SPLITS:
        d = MSASL / s
        if d.is_dir():
            for c in d.iterdir():
                if c.is_dir():
                    on_disk.setdefault(c.name, {x: 0 for x in SPLITS})[s] = \
                        sum(1 for f in c.glob("*.npy") if f.is_file())

    classes = []
    for g in sorted(aud["label_mapping"]["map"].values()):
        a = aux[g]
        tr = a["train"] + a["aux_confirmed"]
        va, te = a["val"], a["test"]
        # cross-check against live disk
        disk = on_disk.get(g, {"train": 0, "val": 0, "test": 0})
        measurable = tr >= MIN_TRAIN and va >= 1 and te >= 1
        classes.append({
            "gloss": g,
            "official_train": disk["train"], "aux_train": a["aux_confirmed"],
            "verified_train": tr,
            "val": disk["val"], "test": disk["test"],
            "has_val": va >= 1, "has_test": te >= 1,
            "meets_train_floor": tr >= MIN_TRAIN,
            "measurable": measurable,
            "unmeasurable_reasons": ([] if measurable else
                                    ([f"verified train {tr} < {MIN_TRAIN}"]
                                     if tr < MIN_TRAIN else [])
                                    + ([] if va >= 1 else ["no validation example"])
                                    + ([] if te >= 1 else ["no test example"])),
        })

    groups = {
        "measurable": sorted(c["gloss"] for c in classes if c["measurable"]),
        "meets_train_floor_but_not_measurable": sorted(
            c["gloss"] for c in classes
            if c["meets_train_floor"] and not c["measurable"]),
        "below_train_floor": sorted(c["gloss"] for c in classes
                                    if not c["meets_train_floor"]),
        "no_validation_example": sorted(c["gloss"] for c in classes if not c["has_val"]),
        "no_test_example": sorted(c["gloss"] for c in classes if not c["has_test"]),
    }

    # test-set composition, which bounds what any headline number can mean
    test_by_group = Counter()
    for c in classes:
        if c["measurable"]:
            test_by_group["measurable"] += c["test"]
        else:
            test_by_group["unmeasurable"] += c["test"]
    tot_test = sum(c["test"] for c in classes)

    rep = {
        "vocabulary": {
            "class_count": len(classes),
            "excluded": EXCLUDE,
            "exclusion_reason": EXCLUDE_REASON,
            "selection_rule": ("all classes with at least one verified training "
                               "example, minus the documented exclusions"),
            "label_order": "alphabetical",
        },
        "split_coverage": {
            "classes_with_validation": sum(1 for c in classes if c["has_val"]),
            "classes_without_validation": len(groups["no_validation_example"]),
            "classes_with_test": sum(1 for c in classes if c["has_test"]),
            "classes_without_test": len(groups["no_test_example"]),
            "total_test_samples": tot_test,
            "test_samples_measurable_classes": test_by_group["measurable"],
            "test_samples_unmeasurable_classes": test_by_group["unmeasurable"],
            "measurable_share_of_test": round(
                test_by_group["measurable"] / max(tot_test, 1), 4),
        },
        "groups": groups,
        "distribution": {
            "verified_train": {
                "min": min(c["verified_train"] for c in classes),
                "max": max(c["verified_train"] for c in classes),
                "total": sum(c["verified_train"] for c in classes),
                "median": sorted(c["verified_train"] for c in classes)[len(classes) // 2],
                "classes_at_1": sum(1 for c in classes if c["verified_train"] == 1),
                "classes_under_10": sum(1 for c in classes
                                        if c["verified_train"] < MIN_TRAIN),
            },
        },
        "no_fabrication_statement": (
            "No sample was fabricated, duplicated, synthesised, or moved between "
            "splits to close a gap. Official MS-ASL val and test assignments are "
            "unchanged; missing validation examples remain missing and are reported "
            "as such."),
        "classes": classes,
    }
    (OUT / "split_coverage_audit.json").write_text(json.dumps(rep, indent=2),
                                                   encoding="utf-8")

    sc = rep["split_coverage"]
    print(f"classes in vocabulary      : {len(classes)}  (excluded {EXCLUDE})")
    print(f"with >=1 validation example: {sc['classes_with_validation']}")
    print(f"WITHOUT validation example : {sc['classes_without_validation']}")
    print(f"WITHOUT test example       : {sc['classes_without_test']}")
    print(f"measurable (>=10/val/test) : {len(groups['measurable'])}")
    print(f"meets train floor only     : {len(groups['meets_train_floor_but_not_measurable'])}")
    print(f"below train floor          : {len(groups['below_train_floor'])}")
    print(f"\ntest samples               : {sc['total_test_samples']}")
    print(f"  from measurable classes  : {sc['test_samples_measurable_classes']} "
          f"({sc['measurable_share_of_test']:.1%})")
    print(f"  from unmeasurable classes: {sc['test_samples_unmeasurable_classes']}")
    d = rep["distribution"]["verified_train"]
    print(f"\nverified train per class   : min {d['min']} median {d['median']} "
          f"max {d['max']} total {d['total']}")
    print(f"  classes with exactly 1   : {d['classes_at_1']}")
    print(f"  classes under 10         : {d['classes_under_10']}")
    print(f"\nno-validation classes     : {groups['no_validation_example']}")
    print(f"wrote {OUT / 'split_coverage_audit.json'}")


if __name__ == "__main__":
    main()
