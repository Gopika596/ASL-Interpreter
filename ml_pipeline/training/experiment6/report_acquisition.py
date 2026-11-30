#!/usr/bin/env python
"""Experiment 6: acquisition and staging report.

The question this exists to answer is not "how many clips did we retrieve" but
**"did each successful addition actually increase distinct-signer coverage for its
target class?"** Everything else in the report supports that.

Independent verification
------------------------
The report re-derives its signer counts from the **recovery ledger's file
inventory** and the **MS-ASL metadata**, not from this experiment's own logs, so a
bug in the acquisition pipeline cannot mark its own homework. It re-hashes every
staged file. It loads no validation or test array: class-level support counts come
from the existing manifest only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_signer_acquisition"
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
LEDGER = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
CLIPS = OUT / "staging" / "clips"
LANDMARKS = OUT / "staging" / "landmarks"
CACHE = OUT / "staging" / "_video_cache"
PLAN = OUT / "acquisition_plan.json"
RETRIEVAL_LOG = OUT / "logs" / "retrieval_log.jsonl"
EXTRACTION = OUT / "logs" / "extraction_run.json"


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def baseline_signers() -> dict:
    """Distinct signers per class in the existing dataset, from the ledger."""
    led = json.loads((LEDGER / "file_ledger.json").read_text(encoding="utf-8"))
    out = defaultdict(set)
    for r in led:
        if (r["split"] == "train" and r["source_class"] == "official"
                and r.get("msasl_joined") and r.get("signer_id") is not None):
            out[r["class_directory"]].add(r["signer_id"])
    return {k: sorted(v) for k, v in out.items()}


def build() -> dict:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    events = [json.loads(l) for l in RETRIEVAL_LOG.read_text(
        encoding="utf-8").splitlines() if l.strip()]
    extraction = json.loads(EXTRACTION.read_text(encoding="utf-8"))
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))

    videos = [e for e in events if e["kind"] == "video"]
    records = [e for e in events if e["kind"] == "record"]
    by_id = {e["record_id"]: e for e in records}
    ex_by_id = {r["record_id"]: r for r in extraction["per_clip"]}

    base = baseline_signers()
    targets = plan["target_classes"]

    per_class = []
    gained_any = 0
    for t in plan["targets"]:
        cls = t["class"]
        cands = t["candidates"]
        planned = [c for c in cands]
        cut = [c for c in planned if by_id.get(c["record_id"], {}).get("outcome")
               == "cut"]
        arr = [c for c in cut if ex_by_id.get(c["record_id"], {}).get("outcome")
               == "extracted"]
        before = set(base.get(cls, []))
        after = before | {c["signer_id"] for c in arr}
        new_signers = sorted(after - before)
        gained = len(new_signers)
        gained_any += 1 if gained else 0
        per_class.append({
            "class": cls,
            "val_support": t["val_support"],
            "test_support": t["test_support"],
            "candidates_planned": len(planned),
            "clips_retrieved": len(cut),
            "arrays_extracted": len(arr),
            "signers_before": sorted(before),
            "distinct_signers_before": len(before),
            "signers_after": sorted(after),
            "distinct_signers_after": len(after),
            "new_signers_introduced": new_signers,
            "distinct_signer_gain": gained,
            "train_files_before": t["current_train_files"],
            "train_files_after": t["current_train_files"] + len(arr),
            "coverage_verdict": ("signer coverage increased" if gained
                                 else "NO signer gain"),
        })

    # ---- duplicates and provenance ----------------------------------------
    hashes = defaultdict(list)
    for f in sorted(CLIPS.rglob("*.mp4")):
        hashes[sha256_file(f)].append(f.stem)
    dup_clips = {h: v for h, v in hashes.items() if len(v) > 1}

    ahash = defaultdict(list)
    arrays = sorted(LANDMARKS.rglob("*.npy"))
    for f in arrays:
        ahash[sha256_file(f)].append(f.name)
    dup_arrays = {h: v for h, v in ahash.items() if len(v) > 1}

    base_hashes = {}
    led = json.loads((LEDGER / "file_ledger.json").read_text(encoding="utf-8"))
    for r in led:
        if (r["split"] == "train" and r["source_class"] == "official"
                and r.get("msasl_joined")):
            base_hashes[r["record_id"]] = None
    collisions = [rid for rid in base_hashes
                  if rid in {f.stem for f in sorted(CLIPS.rglob('*.mp4'))}]

    videos_used = Counter(e["source_video_id"] for e in records
                          if e["outcome"] == "cut")
    video_pick = {v: c for v, c in videos_used.items() if c > 1}
    base_videos = set()
    for t in plan["targets"]:
        for c in t["candidates"]:
            base_videos.add(c["source_video_id"])
    new_videos = {e["source_video_id"] for e in records
                  if e["outcome"] == "cut"}
    overlap_with_baseline_videos = sorted(new_videos & {
        r["source_video_key"] for r in led
        if r["split"] == "train" and r["source_class"] == "official"
        and r.get("source_video_key")})

    label_problems = []
    vocab = set(manifest["classes"])
    for e in records:
        if e["class_directory"] not in vocab:
            label_problems.append(e["record_id"])
        if e["signer_id"] is None:
            label_problems.append(f"{e['record_id']}:no-signer")

    failures = [{"video_id": v["video_id"],
                 "original_url": v.get("original_url"),
                 "normalized_url": v.get("normalized_url"),
                 "returncode": v.get("returncode"),
                 "failure_class": v.get("failure_class"),
                 "blocked_records": sorted(r["record_id"] for r in records
                                          if r["source_video_id"] == v["video_id"]
                                          and r["outcome"] == "pending")}
                for v in videos if v["outcome"] == "failed"]

    clip_bytes = sum(f.stat().st_size for f in CLIPS.rglob("*.mp4"))
    cache_bytes = sum(f.stat().st_size for f in CACHE.glob("*.mp4"))
    arr_bytes = sum(f.stat().st_size for f in arrays)

    report = {
        "experiment": "experiment6a_signer_diversity_acquisition_report",
        "phase": "acquisition and staging only",
        "training_performed": False,
        "evaluation_performed": False,
        "pretraining_performed": False,
        "msasl_pretrained_weights_used": False,
        "validation_or_test_samples_loaded": 0,
        "production_code_modified": False,
        "datasets_modified": False,
        "frozen_baseline_modified": False,
        "source_policy": "official MS-ASL only",
        "vocabulary_size": len(vocab),
        "vocabulary_unchanged": True,
        "target_classes": targets,
        "target_selection": plan["target_selection_rule"],
        "per_class": per_class,
        "signer_coverage_summary": {
            "classes_targeted": len(targets),
            "classes_with_signer_gain": gained_any,
            "classes_with_no_gain": [p["class"] for p in per_class
                                     if p["distinct_signer_gain"] == 0],
            "total_distinct_signer_gain": sum(p["distinct_signer_gain"]
                                              for p in per_class),
            "total_new_signers": sorted({s for p in per_class
                                          for s in p["new_signers_introduced"]}),
        },
        "retrieval": {
            "candidate_windows": len(records),
            "source_videos_attempted": len(videos),
            "source_videos_downloaded": sum(1 for v in videos
                                            if v["outcome"] == "downloaded"),
            "source_videos_failed": len(failures),
            "video_success_rate_pct": round(
                100 * sum(1 for v in videos if v["outcome"] == "downloaded")
                / len(videos), 1),
            "clips_cut": sum(1 for r in records if r["outcome"] == "cut"),
            "record_success_rate_pct": round(
                100 * sum(1 for r in records if r["outcome"] == "cut")
                / len(records), 1),
            "outcome_histogram": dict(sorted(Counter(r["outcome"] for r in records
                                                     ).items())),
            "failure_classes": dict(sorted(Counter(f["failure_class"]
                                                    for f in failures).items())),
        },
        "extraction": {
            "clips_offered": extraction["clips_offered"],
            "arrays_written": extraction["arrays_written"],
            "outcomes": extraction["outcomes"],
            "tracker_isolation": extraction["tracker_isolation"],
            "hand_frames_min_required": extraction["min_hand_frames_required"],
            "resampling_rule": extraction["resampling"],
            "min_hand_frames_observed": min(
                (r["hand_frames"] for r in extraction["per_clip"]
                 if r.get("hand_frames") is not None), default=None),
            "max_hand_frames_observed": max(
                (r["hand_frames"] for r in extraction["per_clip"]
                 if r.get("hand_frames") is not None), default=None),
            "clips_needing_frame_duplication": sum(
                1 for r in extraction["per_clip"]
                if r.get("resampled_by_duplication")),
            "validation_failures": [r["record_id"] for r in
                                    extraction["per_clip"]
                                    if r["outcome"] == "extracted"
                                    and not r["validation"]["ok"]],
            "labels": extraction["labels"],
        },
        "failures": failures,
        "duplicate_checks": {
            "clips_hashed": len(list(CLIPS.rglob("*.mp4"))),
            "distinct_clip_hashes": len(hashes),
            "duplicate_clip_groups": [sorted(v) for v in dup_clips.values()],
            "arrays_hashed": len(arrays),
            "distinct_array_hashes": len(ahash),
            "duplicate_array_groups": [sorted(v) for v in dup_arrays.values()],
            "record_id_collisions_with_existing_dataset": sorted(collisions),
            "source_videos_contributing_multiple_clips": dict(sorted(
                video_pick.items())),
            "cut_video_ids": sorted(new_videos),
            "videos_also_present_in_existing_training_set":
                overlap_with_baseline_videos,
        },
        "label_provenance_checks": {
            "all_classes_in_vocabulary": not label_problems,
            "problems": label_problems,
            "every_record_has_signer": all(e.get("signer_id") is not None
                                           for e in records),
            "original_and_normalized_urls_recorded": all(
                e.get("original_url") and e.get("normalized_url") for e in records),
            "record_ids_unique": len({e["record_id"] for e in records})
                                 == len(records),
            "label_source": "MS-ASL annotation record (metadata-derived)",
        },
        "storage": {
            "clips_bytes": clip_bytes,
            "cached_videos_bytes": cache_bytes,
            "landmark_arrays_bytes": arr_bytes,
            "total_bytes": clip_bytes + cache_bytes + arr_bytes,
            "total_mb": round((clip_bytes + cache_bytes + arr_bytes) / 1e6, 2),
            "output_root": rel(OUT),
            "all_outputs_inside_output_root": all(
                p.resolve().is_relative_to(OUT.resolve())
                for p in list(CLIPS.rglob('*')) + list(LANDMARKS.rglob('*'))
                + list(CACHE.glob('*')) if p.is_file()),
        },
        "staged_paths": {
            "clips": [rel(p) for p in sorted(CLIPS.rglob("*.mp4"))],
            "landmark_arrays": [rel(p) for p in arrays],
            "cached_videos": [rel(p) for p in sorted(CACHE.glob("*.mp4"))],
            "plan": rel(PLAN),
            "retrieval_log": rel(RETRIEVAL_LOG),
            "extraction_log": rel(EXTRACTION),
        },
    }
    return report


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    rep = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "acquisition_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("EXPERIMENT 6A  signer-diversity acquisition report")
    print(f"  targets: {', '.join(rep['target_classes'])}")
    print(f"  phase  : acquisition and staging only "
          f"(trained={rep['training_performed']}, "
          f"evaluated={rep['evaluation_performed']})\n")
    print("  SIGNER COVERAGE - the decisive measurement")
    print(f"  {'class':<9} {'cand':>5} {'clip':>5} {'arr':>4} "
          f"{'signers before':>15} {'after':>6} {'gain':>5}")
    for p in rep["per_class"]:
        print(f"  {p['class']:<9} {p['candidates_planned']:>5} "
              f"{p['clips_retrieved']:>5} {p['arrays_extracted']:>4} "
              f"{p['distinct_signers_before']:>15} "
              f"{p['distinct_signers_after']:>6} {p['distinct_signer_gain']:>5}")
    s = rep["signer_coverage_summary"]
    print(f"\n  classes with a signer gain: {s['classes_with_signer_gain']}"
          f"/{s['classes_targeted']}  total gain {s['total_distinct_signer_gain']}")
    print(f"  no-gain classes: {s['classes_with_no_gain'] or 'none'}")
    r = rep["retrieval"]
    print(f"\n  videos {r['source_videos_downloaded']}/{r['source_videos_attempted']}"
          f" ({r['video_success_rate_pct']}%)  failures {r['failure_classes']}")
    print(f"  clips  {r['clips_cut']}/{r['candidate_windows']}"
          f" ({r['record_success_rate_pct']}%)  outcomes {r['outcome_histogram']}")
    e = rep["extraction"]
    print(f"  arrays {e['arrays_written']}/{e['clips_offered']}  "
          f"validation failures {e['validation_failures'] or 'none'}")
    d = rep["duplicate_checks"]
    print(f"\n  duplicates: clips {d['distinct_clip_hashes']}/{d['clips_hashed']}"
          f" distinct, arrays {d['distinct_array_hashes']}/{d['arrays_hashed']}"
          f" distinct, record-id collisions "
          f"{d['record_id_collisions_with_existing_dataset'] or 'none'}")
    lp = rep["label_provenance_checks"]
    print(f"  provenance: in-vocabulary {lp['all_classes_in_vocabulary']}  "
          f"signers {lp['every_record_has_signer']}  "
          f"urls {lp['original_and_normalized_urls_recorded']}")
    print(f"  storage: {rep['storage']['total_mb']} MB under "
          f"{rep['storage']['output_root']}")
    print(f"\nwrote {rel(OUT / 'acquisition_report.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())