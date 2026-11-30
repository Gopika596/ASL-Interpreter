#!/usr/bin/env python
"""Task 3: 100-class model feasibility.

Answers the milestone question honestly and, only if a class genuinely lacks
data, refuses to invent it.

Three questions, in order:
  1. Does every one of the 100 classes have at least one VERIFIED training
     example? If not, name exactly which and why.
  2. Which classes have enough verified data to be *evaluated* (independent
     val and test examples)? A 100-output model over classes with 1-2 training
     sequences demonstrates vocabulary coverage, not recognition capability,
     and the two must not be conflated.
  3. What is the largest vocabulary that is defensible as a *recognition*
     model, versus the largest that is merely *representable* as a label set?
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AUDIT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28" / "final_dataset_audit.json"
INVENTORY = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
             / "candidate_inventory_day6.json")
LIVENESS = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
            / "source_liveness.json")
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100"
MIN_TRAIN_RECOGNITION = 10
MIN_TRAIN_REPRESENTABLE = 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    inv = {c["gloss"]: c for c in json.loads(
        INVENTORY.read_text(encoding="utf-8"))["classes"]}
    live = json.loads(LIVENESS.read_text(encoding="utf-8"))["per_source"]
    rows = audit["classes"]

    have_any = []
    missing_any = []
    recognition = []
    representable = []
    unevaluable = []

    for r in rows:
        g = r["gloss"]
        train_total = r["train"] + r["aux_confirmed"]
        cand = inv.get(g, {})
        remaining = cand.get("wlasl_instances", 0)
        c = {
            "gloss": g,
            "official_train": r["train"],
            "aux_train": r["aux_confirmed"],
            "verified_train_total": train_total,
            "val": r["val"], "test": r["test"],
            "wlasl_candidates_total": remaining,
            "wlasl_candidates_unattempted": max(0, remaining),
        }
        if train_total >= MIN_TRAIN_RECOGNITION:
            recognition.append(g)
            representable.append(g)
            c["verdict"] = "defensible-for-recognition"
        elif train_total >= MIN_TRAIN_REPRESENTABLE:
            representable.append(g)
            c["verdict"] = "representable-only"
            reason = []
            if r["train"] + r["aux_confirmed"] < MIN_TRAIN_RECOGNITION:
                reason.append(f"only {train_total} verified training sequences")
            if r["val"] == 0:
                reason.append("no validation example (checkpoint selection impossible)")
            if r["test"] == 0:
                reason.append("no test example (per-class metric impossible)")
            c["why_not_recognition"] = "; ".join(reason)
            unevaluable.append(c)
        else:
            missing_any.append(c)
        c["evaluable"] = r["val"] >= 1 and r["test"] >= 1
        have_any.append(c)

    no_data = [c for c in missing_any]
    # classes that have data but no independent val/test
    thin = [c for c in unevaluable if c["evaluable"]]
    no_val_or_test = [c for c in unevaluable if not c["evaluable"]]

    payload = {
        "question_1_all_100_have_a_verified_training_example": {
            "answer": not no_data,
            "classes_with_zero_verified_training_data": [c["gloss"] for c in no_data],
            "count": len(no_data),
            "detail": no_data,
        },
        "question_2_vocabulary_coverage_vs_recognition_capability": {
            "define": (
                "VOCABULARY COVERAGE = the model's output layer can emit the label. "
                "RECOGNITION CAPABILITY = the class has enough verified training "
                "sequences and independent val and test examples for its measured "
                "score to mean anything. A 100-output softmax is coverage, not "
                "capability."),
            "all_100_labels_available": len(representable),
            "classes_never_attempted_but_with_candidates": sorted(
                c["gloss"] for c in have_any
                if c["wlasl_candidates_unattempted"] > 0
                and c["verified_train_total"] < MIN_TRAIN_RECOGNITION),
        },
        "question_3_largest_defensible_vocabulary": {
            "recognition_vocabulary": len(recognition),
            "recognition_classes": recognition,
            "representable_vocabulary": len(representable),
            "representable_classes": representable,
            "min_train_for_recognition": MIN_TRAIN_RECOGNITION,
            "representable_but_not_recognisable": len(unevaluable),
        },
        "shortest_feasible_path_to_100_class_recognition": {
            "classes_needing_10_verified_train_examples": len(
                representable) - len(recognition) + len(no_data),
            "classes_with_unattempted_wlasl_candidates": sorted(
                c["gloss"] for c in have_any
                if c["wlasl_candidates_unattempted"] > 0),
            "total_unattempted_candidates": sum(
                c["wlasl_candidates_unattempted"] for c in have_any),
            "classes_with_no_remaining_candidates": sorted(
                c["gloss"] for c in have_any
                if c["wlasl_candidates_unattempted"] == 0),
            "live_sources_remaining": sorted(
                s for s, v in live.items() if v["verdict"] == "live"),
        },
        "per_class": sorted(have_any, key=lambda c: c["verified_train_total"]),
    }
    (OUT / "feasibility.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    q1 = payload["question_1_all_100_have_a_verified_training_example"]
    q3 = payload["question_3_largest_defensible_vocabulary"]
    p = payload["shortest_feasible_path_to_100_class_recognition"]
    print(f"Q1  all 100 classes have >=1 verified train example : {q1['answer']}")
    print(f"    classes with ZERO verified training data       : {q1['count']} "
          f"{[c['gloss'] for c in no_data]}")
    print(f"\nQ2  vocabulary coverage (all 100 labels emittable)  : "
          f"{payload['question_2_vocabulary_coverage_vs_recognition_capability']['all_100_labels_available']}")
    print(f"Q3  recognition vocabulary (>=10 verified train)    : "
          f"{q3['recognition_vocabulary']}")
    print(f"    representable but NOT recognisable              : "
          f"{q3['representable_but_not_recognisable']}")
    print(f"    of those, no independent val or test            : {len(no_val_or_test)}")
    print(f"\nPath to 100-class recognition:")
    print(f"  classes still short of 10 verified train : "
          f"{p['classes_needing_10_verified_train_examples']}")
    print(f"  un-attempted WLASL candidates remaining  : {p['total_unattempted_candidates']}")
    print(f"  classes with no candidates left          : "
          f"{len(p['classes_with_no_remaining_candidates'])} "
          f"{p['classes_with_no_remaining_candidates']}")
    print(f"  live sources remaining                  : {len(p['live_sources_remaining'])}")
    print(f"\nwrote {OUT / 'feasibility.json'}")


if __name__ == "__main__":
    main()
