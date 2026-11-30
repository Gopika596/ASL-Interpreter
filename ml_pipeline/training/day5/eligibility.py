#!/usr/bin/env python
"""Task 4: vocabulary eligibility and split-design analysis for acquired data.

Answers, from the audited data only:
  1. What is the largest defensible vocabulary now?
  2. Can the acquired sequences be mixed into the official splits without
     compromising signer independence, split integrity or evaluation validity?
  3. What should the next training experiment be?

No training is run. The point is to decide whether one *should* be.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
COVERAGE = OUT_DIR / "coverage_by_class.json"
PROGRESS = OUT_DIR / "acquisition_progress.json"
MANIFEST = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json")
RESULT = OUT_DIR / "vocabulary_eligibility.json"

MIN_TRAIN = 10
MIN_VAL = 1
MIN_TEST = 1


def main():
    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))
    rows = cov["rows"]
    recs = json.loads(PROGRESS.read_text(encoding="utf-8"))

    # eligible set is needed by the provenance checks below, so resolve it first
    def base_ok(r):
        return (r["train"] >= MIN_TRAIN and r["val"] >= MIN_VAL and r["test"] >= MIN_TEST)

    elig = sorted(r["gloss"] for r in rows if base_ok(r))
    elig_set = set(elig)

    # --- provenance overlap, measured by VIDEO, not by signer id --------- #
    # signer_id is namespaced per corpus: MS-ASL signer 9 signs in
    # G77ZoILMYw4 while WLASL "signer 9" (asl5200) signs in 2oaCeSdHG-A,
    # SiBub8VD5wo and others. Comparing the bare integers invents a collision
    # between two different people. Video identity is the meaningful test.
    msasl_signers = set()
    msasl_videos = set()
    if MANIFEST.is_file():
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for r in m.get("records", []):
            if r.get("signer_id") is not None:
                msasl_signers.add(r["signer_id"])
            vid = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
            if vid:
                msasl_videos.add(vid)
    acquired = [r for r in recs if r.get("accepted")]
    acquired_signers = sorted({r["signer_id"] for r in acquired
                               if r.get("signer_id") is not None})
    acquired_videos = sorted({r["video_id"] for r in acquired})
    video_overlap = sorted(set(acquired_videos) & msasl_videos)
    naive_id_overlap = sorted(set(acquired_signers) & msasl_signers)

    # --- cross-corpus instance overlap -------------------------------------- #
    # northtexas and MS-ASL draw on the same source videos, so the same
    # (gloss, video) can exist in both. Those are the clips that would create a
    # genuine duplicate if acquired data were merged into train.
    msasl_by_gv: dict[tuple, list] = {}
    if MANIFEST.is_file():
        for r in m.get("records", []):
            vid = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
            if vid:
                msasl_by_gv.setdefault((r.get("gloss", "").upper(), vid), []).append(
                    r.get("split"))
    instance_overlap = []
    for r in acquired:
        key = (r["gloss"].upper(), r["video_id"])
        if key in msasl_by_gv:
            instance_overlap.append({
                "gloss": r["gloss"], "video_id": r["video_id"],
                "frames": [r["frame_start"], r["frame_end"]],
                "label_status": r.get("label_status"),
                "msasl_splits": sorted(set(x for x in msasl_by_gv[key] if x)),
                "class_is_eligible": r["gloss"] in elig_set,
            })

    # --- eligible vocabulary, with and without acquired data --------------- #
    def eligible(pred):
        return [r["gloss"] for r in rows if pred(r)]

    def with_acq_ok(r):
        # acquired sequences have no official split, so the only honest way to
        # count them is as extra TRAIN samples
        return (r["train"] + r["acquired_day5"] >= MIN_TRAIN
                and r["val"] >= MIN_VAL and r["test"] >= MIN_TEST)

    elig_acq = sorted(eligible(with_acq_ok))
    gained = [r for r in rows if r["acquired_day5"] > 0]
    gained_in_elig = [r["gloss"] for r in gained if r["gloss"] in elig]

    # --- what a 32-class target would require ----------------------------- #
    candidates_by_train = sorted(
        rows, key=lambda r: -(r["train"] + r["acquired_day5"]))
    need = []
    for r in candidates_by_train:
        gap = MIN_TRAIN - (r["train"] + r["acquired_day5"])
        need.append({
            "gloss": r["gloss"],
            "train": r["train"], "val": r["val"], "test": r["test"],
            "day5": r["acquired_day5"],
            "short_by": max(0, gap),
            "candidates_live": r["candidates_live_source"],
            "blockers": ([f"val=0"] if r["val"] == 0 else [])
                         + ([f"test=0"] if r["test"] == 0 else []),
        })

    payload = {
        "rule": {
            "min_train": MIN_TRAIN, "min_val": MIN_VAL, "min_test": MIN_TEST,
            "why": ("train>=10 so the class is learnable at all; val>=1 so early "
                    "stopping and validation-based checkpoint selection are possible; "
                    "test>=1 so per-class test metrics exist"),
        },
        "largest_defensible_vocabulary": {
            "official_data_only": len(elig),
            "classes": elig,
            "if_acquired_counted_as_train": len(elig_acq),
            "classes_if_counted": elig_acq,
            "changed_by_acquisition": bool(set(elig_acq) != set(elig)),
            "acquisition_added_classes": sorted(set(elig_acq) - set(elig)),
        },
        "acquisition_effect": {
            "classes_gained": [r["gloss"] for r in gained],
            "confirmed_sequences": sum(r["acquired_day5"] for r in rows),
            "classes_gained_that_were_already_eligible": gained_in_elig,
            "verdict": ("No change. Every class that gained data was already far "
                        "below the train floor, and 1-2 extra samples cannot close a "
                        "gap of 5-10. The 24-class vocabulary is unchanged."),
        },
        "signer_independence": {
            "msasl_signers": len(msasl_signers),
            "acquired_signers": acquired_signers,
            "naive_signer_id_overlap": naive_id_overlap,
            "naive_overlap_is_an_artefact": True,
            "naive_overlap_artefact_note": (
                "signer_id is namespaced per corpus. MS-ASL signer 9 signs in "
                "G77ZoILMYw4; WLASL 'signer 9' (asl5200) signs in 2oaCeSdHG-A, "
                "SiBub8VD5wo, Qc7Dc_qF5NI. The integers collide; the people and "
                "videos do not."),
            "acquired_videos": acquired_videos,
            "msasl_videos": len(msasl_videos),
            "video_overlap": video_overlap,
            "clean": not video_overlap,
            "note": ("signer_id is namespaced per corpus, so the integer overlap is an "
                     "artefact. Video identity is the meaningful test. The 4 shared "
                     "videos are northtexas compilations that MS-ASL also draws on."),
        },
        "cross_corpus_instance_overlap": {
            "definition": ("acquired (gloss, video) pairs that already exist somewhere "
                           "in MS-ASL - i.e. the same sign from the same source video"),
            "count": len(instance_overlap),
            "detail": instance_overlap,
            "affects_eligible_classes": [i for i in instance_overlap
                                         if i["class_is_eligible"]],
            "risk": ("These would duplicate an official MS-ASL instance if acquired "
                     "data were merged into train. None belongs to the 24-class "
                     "eligible vocabulary, so the exp_24 experiment is unaffected, but "
                     "any future experiment covering DRINK, HURT or ORANGE must drop "
                     "or dedupe them first."),
        },
        "split_design": {
            "current_state": "acquired sequences are flat in an isolated tree with no split assignment",
            "safe_to_mix_into_train_only": True,
            "safe_to_mix_into_val_or_test": False,
            "reasons": {
                "val": ("acquired val samples would change the selection set away from "
                        "the official MS-ASL val split, invalidating comparison with "
                        "exp_16 and exp_24"),
                "test": ("adding to test makes the headline number incomparable with "
                         "every prior experiment and removes the guarantee that test "
                         "was never used for selection"),
                "signer": ("mixing one signer into a split is safe; mixing several "
                           "acquired signers into val would concentrate the val set "
                           "on WLASL signers and bias checkpoint selection"),
            },
            "recommendation": ("Do not mix in this sprint. The acquisition did not "
                               "change the eligible vocabulary, so an official-split "
                               "experiment would be numerically identical to exp_24 "
                               "while carrying an extra, unaccounted-for distribution "
                               "shift. Record the sequences with provenance and use "
                               "them only in an explicitly designed auxiliary split."),
        },
        "next_experiment": {
            "largest_defensible_vocabulary": len(elig),
            "recommended": "no new training run this sprint",
            "rationale": [
                f"the eligible vocabulary is {len(elig)} classes, identical to exp_24, "
                "so a retrain would reproduce the same experiment",
                "the Day 4 sweep already showed the ceiling is data volume, not "
                "regularization or architecture",
                "single-seed results on a 143-sample validation set cannot resolve "
                "the differences a new run would be asked to resolve",
            ],
            "prerequisites_before_a_larger_run": [
                "acquisition sufficient to lift a class from 1-5 train samples to >=10, "
                "which requires a source the priority list does not currently list",
                "an explicit, documented split design for WLASL-derived data",
                "multi-seed evaluation and bootstrap confidence intervals so results "
                "are interpretable",
            ],
        },
        "shortfall_table": need,
    }
    RESULT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    v = payload["largest_defensible_vocabulary"]
    print(f"largest defensible vocabulary (official data) : {v['official_data_only']} classes")
    print(f"if acquired data counted as train              : {v['if_acquired_counted_as_train']} classes")
    print(f"vocabulary changed by acquisition             : {v['changed_by_acquisition']}")
    print(f"\nclasses that gained confirmed data           : {payload['acquisition_effect']['classes_gained']}")
    print(f"  of which already eligible                   : {gained_in_elig or 'none'}")
    print(f"\nsigner independence: MS-ASL videos={len(msasl_videos)} "
          f"acquired videos={len(acquired_videos)}")
    print(f"  shared source videos : {video_overlap}")
    print(f"  naive signer-id overlap: {naive_id_overlap} (namespace artefact)")
    print(f"\ncross-corpus instance overlap (same gloss + same video): "
          f"{len(instance_overlap)}")
    for i in instance_overlap:
        print(f"  {i['gloss']:<9}{i['video_id']:<13}frames {i['frames']} "
              f"MS-ASL split={i['msasl_splits']} status={i['label_status']} "
              f"eligible_class={i['class_is_eligible']}")
    print(f"\nnext experiment: {payload['next_experiment']['recommended']}")
    print(f"  -> {payload['next_experiment']['largest_defensible_vocabulary']} classes")
    print(f"\nwrote {RESULT}")


if __name__ == "__main__":
    main()
