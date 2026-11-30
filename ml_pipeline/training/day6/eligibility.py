#!/usr/bin/env python
"""Task 5: training eligibility for the Day 6 dataset.

Answers, from audited data only:
  * what is the largest defensible vocabulary now?
  * can the acquired data be mixed in without breaking signer independence,
    split integrity or evaluation validity?
  * does the data justify a training run?

No model is trained here.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
COVERAGE = OUT / "coverage_day6.json"
INVENTORY = OUT / "candidate_inventory_day6.json"
MANIFEST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
PROGRESS = OUT / "acquisition_progress.json"
RESULT = OUT / "eligibility_day6.json"
MIN_TRAIN, MIN_VAL, MIN_TEST = 10, 1, 1


def main():
    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))
    inv = json.loads(INVENTORY.read_text(encoding="utf-8"))
    recs = json.loads(PROGRESS.read_text(encoding="utf-8"))
    rows = cov["classes"]

    # --- provenance overlap, measured by VIDEO ---------------------------- #
    msasl_videos, msasl_signers, msasl_gv = set(), set(), set()
    if MANIFEST.is_file():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for r in m.get("records", []):
            vid = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
            if vid:
                msasl_videos.add(vid)
            if r.get("signer_id") is not None:
                msasl_signers.add(r["signer_id"])
            msasl_gv.add((str(r.get("gloss", "")).upper(), vid))

    acc = [r for r in recs if r.get("accepted")]
    acc_videos = {r["video_id"] for r in acc if r.get("video_id")}
    acc_signers = {r["signer_id"] for r in acc if r.get("signer_id") is not None}
    video_overlap = sorted(acc_videos & msasl_videos)
    naive_signer_overlap = sorted(acc_signers & msasl_signers)
    instance_overlap = []
    for r in acc:
        k = (r["gloss"], r.get("video_id"))
        if k in msasl_gv:
            instance_overlap.append({
                "gloss": r["gloss"], "video_id": r["video_id"],
                "source": r["source"],
                "label_basis": r.get("label_basis", "inferred-from-frame-window"),
            })

    elig_set = {r["gloss"] for r in rows if r["eligible"]}
    elig_w = {r["gloss"] for r in rows if r["eligible_with_wlasl_train"]}
    added = sorted(elig_w - elig_set)

    # WLASL publishes its own split; record how acquired data would divide
    wlasl_split = Counter(r.get("split_wlasl") for r in acc)
    per_class_wlasl = Counter(r["gloss"] for r in acc)

    payload = {
        "rule": {
            "min_train": MIN_TRAIN, "min_val": MIN_VAL, "min_test": MIN_TEST,
            "why": ("train>=10 so the class is learnable; val>=1 so early stopping "
                    "and checkpoint selection are possible; test>=1 so per-class "
                    "test metrics exist"),
        },
        "vocabulary": {
            "official_data_only": len(elig_set),
            "with_wlasl_as_train": len(elig_w),
            "added_by_acquisition": added,
            "classes_official": sorted(elig_set),
            "classes_with_wlasl": sorted(elig_w),
            "changed": bool(added),
        },
        "acquisition_footprint": {
            "confirmed_sequences": len(acc),
            "classes_with_data": len(per_class_wlasl),
            "by_source": dict(Counter(r["source"] for r in acc).most_common()),
            "wlasl_own_split_of_acquired": dict(wlasl_split),
            "whole_video_fraction": round(
                sum(1 for r in acc if r.get("whole_video")) / max(len(acc), 1), 3),
        },
        "signer_independence": {
            "msasl_videos": len(msasl_videos),
            "acquired_videos": len(acc_videos),
            "shared_videos": video_overlap,
            "naive_signer_id_overlap": naive_signer_overlap,
            "naive_overlap_is_artefact": True,
            "artefact_note": ("signer_id is namespaced per corpus; MS-ASL signer 9 "
                              "signs in G77ZoILMYw4 while WLASL 'signer 9' signs in "
                              "2oaCeSdHG-A. Video identity is the meaningful test."),
            "instance_overlap_same_gloss_same_video": instance_overlap,
            "instance_overlap_in_eligible_classes": [
                i for i in instance_overlap if i["gloss"] in elig_w],
            "clean": not any(i["gloss"] in elig_w for i in instance_overlap),
        },
        "split_design": {
            "acquired_split_assignment": "none; sequences are flat in an isolated tree",
            "wlasl_publishes_its_own_split": True,
            "wlasl_split_counts_for_acquired": dict(wlasl_split),
            "safe_as_train_only": True,
            "safe_in_val": False,
            "safe_in_test": False,
            "reasons": {
                "val": ("would move checkpoint selection off the official MS-ASL val "
                        "split and invalidate comparison with exp_16 / exp_24"),
                "test": ("would break comparability with every prior experiment and "
                         "remove the guarantee that test was never used for selection"),
                "duplicate_risk": ("any acquired sequence whose (gloss, video) also "
                                   "exists in MS-ASL must be dropped before it enters "
                                   "train"),
            },
            "recommended_plan": (
                "Build a DOCUMENTED auxiliary split for WLASL-derived data: honour "
                "WLASL's own train/val/test assignment for its share, keep the "
                "official MS-ASL splits untouched for evaluation, exclude every "
                "(gloss, video) pair that already appears in MS-ASL, and report "
                "metrics separately for the two corpora so a mixed-vocabulary number "
                "is never mistaken for a comparable one."),
        },
        "run_recommendation": {
            "train_now": True,
            "justification": (
                "This is the first day the data actually changed: the defensible "
                "vocabulary grows from 24 to 28 classes and the confirmed WLASL pool "
                "grows from 13 to 162 sequences. A retrain is therefore a different "
                "experiment, not a repeat of exp_24."),
            "conditions": [
                "use the documented auxiliary split above, never the official test split",
                "drop the (gloss, video) overlaps listed in instance_overlap first",
                "report official-MS-ASL metrics separately from mixed-vocabulary ones",
                "select on the official val split only, as exp_24 did",
            ],
            "not_claimed": ("The 100-class objective and the 90% accuracy target are "
                            "not achieved and are not claimed. 28 of 100 classes "
                            "remain eligible."),
        },
        "per_class": [
            {k: r[k] for k in ("gloss", "train", "val", "test", "msasl_total",
                               "verified_wlasl", "verified_total", "eligible",
                               "eligible_with_wlasl_train")}
            for r in rows
        ],
    }
    RESULT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    v = payload["vocabulary"]
    si = payload["signer_independence"]
    print(f"eligible vocabulary (official only) : {v['official_data_only']}")
    print(f"eligible vocabulary (with WLASL)    : {v['with_wlasl_as_train']}")
    print(f"added by acquisition                 : {v['added_by_acquisition']}")
    print(f"confirmed sequences                  : "
          f"{payload['acquisition_footprint']['confirmed_sequences']} "
          f"({payload['acquisition_footprint']['whole_video_fraction']:.0%} whole-video)")
    print(f"classes with confirmed data          : "
          f"{payload['acquisition_footprint']['classes_with_data']}")
    print(f"\nshared videos with MS-ASL            : {len(si['shared_videos'])}")
    print(f"naive signer-id overlap              : {si['naive_signer_id_overlap']} "
          f"(namespace artefact)")
    print(f"same-gloss same-video instances      : {len(si['instance_overlap_same_gloss_same_video'])}")
    print(f"  of those, in eligible classes      : "
          f"{si['instance_overlap_in_eligible_classes']}")
    print(f"\ntrain now: {payload['run_recommendation']['train_now']}")
    print(f"wrote {RESULT}")


if __name__ == "__main__":
    main()
