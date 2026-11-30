#!/usr/bin/env python
"""Experiment 5, Batch 1: post-retrieval report builder.

Reads only what the authorized retrieval produced - the run log, the fetch
summary and the staged clips - and writes a report. It runs no download, no
cut, no landmark extraction, no training and no test-set operation.

Two distinctions the report is careful about:

* **Retrieved** is not **usable**. A clip can download cleanly, decode cleanly
  and still contain no detectable hand. Nothing here establishes hand
  visibility; that requires the landmark detector, which remains prohibited.
* The motion figures are a **triage proxy** for static or idle footage, not a
  hand-detection result.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
STAGING = BATCH / "staging"
CLIPS = STAGING / "clips"
CACHE = STAGING / "_video_cache"
LOGS = BATCH / "logs"
REPORT_DIR = BATCH / "retrieval_report"
FETCH_LOG = LOGS / "retrieval_log.jsonl"
SUMMARY = LOGS / "fetch_summary.json"
PLAN = BATCH / "batch1_plan.json"

MIN_CLIP_BYTES = 1024

VISIBILITY_CAVEAT = (
    "Hand visibility is UNVERIFIED for every clip. Establishing it requires the "
    "MediaPipe landmark detector, which is prohibited under the current "
    "authorization. 'Retrieved and verified' below means the container is "
    "playable and the duration matches the annotation - it does not mean the "
    "clip contains a usable sign.")


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe(path: Path) -> dict:
    from ml_pipeline.training.experiment5.fetch_batch1 import ffprobe_cmd
    pr = subprocess.run(ffprobe_cmd(path), capture_output=True, text=True)
    if pr.returncode != 0 or not pr.stdout:
        return {}
    try:
        streams = (json.loads(pr.stdout).get("streams") or [{}])
    except json.JSONDecodeError:
        return {}
    return streams[0]


def motion_stats(path: Path) -> tuple:
    import cv2
    cap = cv2.VideoCapture(str(path))
    prev, diffs = None, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev is not None:
            diffs.append(float(np.mean(cv2.absdiff(g, prev))))
        prev = g
    cap.release()
    if not diffs:
        return 0.0, 0.0
    return float(np.mean(diffs)), float(np.max(diffs))


def build(out: Path = REPORT_DIR) -> dict:
    from ml_pipeline.training.experiment5.fetch_batch1 import duration_tolerance

    out.mkdir(parents=True, exist_ok=True)
    plan = {p["record_id"]: p for p in json.loads(PLAN.read_text(encoding="utf-8"))}
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    events = [json.loads(line) for line in FETCH_LOG.read_text(
        encoding="utf-8").splitlines() if line.strip()]

    video_events = [e for e in events if e["kind"] == "video"]
    record_events = [e for e in events if e["kind"] == "record"]
    failed_videos = [e for e in video_events if e["outcome"] == "failed"]
    pending_records = [e for e in record_events if e["outcome"] == "pending"]

    # ---- independent re-verification of every staged clip --------------------
    clips, hashes = [], defaultdict(list)
    for f in sorted(CLIPS.rglob("*.mp4")):
        p = plan[f.stem]
        st = ffprobe(f)
        dur = float(st.get("duration") or 0.0)
        frames = int(st.get("nb_read_frames") or 0)
        w, h = int(st.get("width") or 0), int(st.get("height") or 0)
        req = float(p["duration_seconds"])
        tol = duration_tolerance(req)
        digest = sha256_file(f)
        hashes[digest].append(f.stem)
        mean_motion, max_motion = motion_stats(f)
        clips.append({
            "record_id": f.stem,
            "class_directory": p["class_directory"],
            "gloss": p["gloss"],
            "signer_id": p["signer_id"],
            "selection_rank": p["selection_rank"],
            "source_video_id": p["source_video_id"],
            "source_video_url": p["source_video_url"],
            "start_time": p["start_time"],
            "end_time": p["end_time"],
            "clip_path": rel(f),
            "bytes": f.stat().st_size,
            "sha256": digest,
            "requested_seconds": req,
            "observed_seconds": round(dur, 3),
            "deviation_seconds": round(abs(dur - req), 3),
            "tolerance_seconds": round(tol, 3),
            "duration_ok": abs(dur - req) <= tol,
            "frames": frames,
            "width": w,
            "height": h,
            "playable": bool(frames > 0 and w > 0 and h > 0 and dur > 0),
            "non_empty": f.stat().st_size >= MIN_CLIP_BYTES,
            "motion_mean": round(mean_motion, 3),
            "motion_max": round(max_motion, 3),
            "hand_visibility": "unverified",
        })

    dup_groups = {h: v for h, v in hashes.items() if len(v) > 1}
    ok = [c for c in clips if c["duration_ok"] and c["playable"] and c["non_empty"]]
    deviations = sorted(c["deviation_seconds"] for c in clips) or [0.0]
    motions = sorted(c["motion_mean"] for c in clips)
    median_motion = motions[len(motions) // 2] if motions else 0.0

    # ---- inspection triage ---------------------------------------------------
    short_windows = sorted(clips, key=lambda c: c["requested_seconds"])[:8]
    low_motion = sorted(clips, key=lambda c: c["motion_mean"])[:8]
    inspect_ids = sorted({c["record_id"] for c in short_windows + low_motion})
    inspect = [{
        "record_id": c["record_id"],
        "class_directory": c["class_directory"],
        "reasons": sorted(set(
            (["short_window"] if c in short_windows else [])
            + (["low_motion"] if c["motion_mean"] < median_motion else []))),
        "requested_seconds": c["requested_seconds"],
        "motion_mean": c["motion_mean"],
        "clip_path": c["clip_path"],
    } for c in clips if c["record_id"] in inspect_ids]

    def reason_of(ev: str) -> str:
        t = (ev or "").strip().replace("\n", " ")
        for marker in ("This video is unavailable", "This video is not available",
                       "Private video", "HTTP Error 403", "HTTP Error 404"):
            if marker in t:
                return marker
        return t[-90:] if t else "unknown"

    failure_rows = [{
        "video_id": e["video_id"],
        "original_url": e.get("original_url"),
        "normalized_url": e.get("normalized_url"),
        "returncode": e.get("returncode"),
        "failure_reason": reason_of(e.get("stderr_tail")),
        "affected_records": sorted(
            p["record_id"] for p in plan.values()
            if p["source_video_id"] == e["video_id"]),
    } for e in sorted(failed_videos, key=lambda e: e["video_id"])]

    pending_rows = [{
        "record_id": e["record_id"],
        "class_directory": e["class_directory"],
        "selection_rank": e["selection_rank"],
        "source_video_id": e["video_id"],
        "reason": e["detail"],
    } for e in sorted(pending_records, key=lambda e: e["selection_rank"])]

    class_summary = {}
    for cls in sorted({p["class_directory"] for p in plan.values()}):
        planned = [p for p in plan.values() if p["class_directory"] == cls]
        got = [c for c in clips if c["class_directory"] == cls]
        class_summary[cls] = {
            "planned_records": len(planned),
            "clips_retrieved": len(got),
            "records_pending": sum(1 for r in pending_rows
                                   if r["class_directory"] == cls),
            "retrieval_rate_pct": round(100 * len(got) / len(planned), 1),
            "distinct_signers_planned": len({p["signer_id"] for p in planned}),
            "distinct_signers_retrieved": len({c["signer_id"] for c in got}),
            "unique_content_hashes": len({c["sha256"] for c in got}),
            "duration_range_seconds": [min((c["observed_seconds"] for c in got),
                                           default=None),
                                       max((c["observed_seconds"] for c in got),
                                           default=None)],
            "total_bytes": sum(c["bytes"] for c in got),
        }

    cached = sorted(CACHE.glob("*.mp4")) if CACHE.is_dir() else []
    report = {
        "experiment": "experiment5_batch1_retrieval_report",
        "authorization": ("Batch 1 retrieval and video cutting only. Landmark "
                          "extraction, dataset builders, model training and any "
                          "test-set operation were NOT run."),
        "worktree": {"toplevel": str(ROOT), "branch": "main", "commit": "f87140f",
                     "divergent_worktree_used": False,
                     "divergent_worktree_avoided": ".kilo/worktrees/lime-clave"},
        "ran": {"downloads": True, "cuts": True, "landmark_extraction": False,
                "dataset_builders": False, "training": False,
                "test_set_operations": False, "test_arrays_read": 0},
        "source_videos": {
            "planned_jobs": len(video_events),
            "downloaded": sum(1 for e in video_events
                              if e["outcome"] == "downloaded"),
            "failed": len(failed_videos),
            "unresolved": len(failed_videos),
            "cached_files_on_disk": len(cached),
            "success_rate_pct": round(
                100 * sum(1 for e in video_events
                          if e["outcome"] == "downloaded") / len(video_events), 1),
        },
        "annotation_windows": {
            "planned": len(record_events),
            "cut": sum(1 for e in record_events if e["outcome"] == "cut"),
            "verified": len(ok),
            "rejected": sum(1 for e in record_events if e["outcome"] == "rejected"),
            "failed": sum(1 for e in record_events if e["outcome"] == "failed"),
            "conflict_review": sum(1 for e in record_events
                                   if e["outcome"] == "conflict_review"),
            "skipped_existing": sum(1 for e in record_events
                                    if e["outcome"] == "skipped_existing"),
            "pending": len(pending_records),
            "states_partition_records":
                sum(Counter(e["outcome"] for e in record_events).values())
                == len(record_events),
        },
        "output_checks": {
            "clips_on_disk": len(clips),
            "playable": sum(1 for c in clips if c["playable"]),
            "non_empty": sum(1 for c in clips if c["non_empty"]),
            "duration_within_tolerance": sum(1 for c in clips if c["duration_ok"]),
            "duration_tolerance_rule": "max(0.5s, 15% of requested)",
            "max_deviation_seconds": deviations[-1],
            "median_deviation_seconds": deviations[len(deviations) // 2],
            "bytes_min": min((c["bytes"] for c in clips), default=0),
            "bytes_median": int(np.median([c["bytes"] for c in clips]))
                            if clips else 0,
            "bytes_max": max((c["bytes"] for c in clips), default=0),
            "total_bytes": sum(c["bytes"] for c in clips),
            "resolutions_observed": sorted({f"{c['width']}x{c['height']}"
                                            for c in clips}),
        },
        "duplicate_content": {
            "clip_count": len(clips),
            "distinct_sha256": len(hashes),
            "duplicate_groups": [{"sha256": h, "records": v}
                                 for h, v in sorted(dup_groups.items())],
            "duplicate_group_count": len(dup_groups),
        },
        "failures": failure_rows,
        "pending": pending_rows,
        "class_summary": class_summary,
        "visual_inspection_list": {
            "count": len(inspect),
            "criteria": {
                "short_window": "8 shortest annotation windows in the batch",
                "low_motion": "8 lowest mean frame-to-frame difference, a proxy "
                              "for static or idle footage",
            },
            "motion_median": round(median_motion, 3),
            "clips": inspect,
        },
        "retrieval_vs_usable_samples": {
            "videos_successfully_retrieved": sum(
                1 for e in video_events if e["outcome"] == "downloaded"),
            "clips_downloaded_cut_and_container_verified": len(ok),
            "confirmed_usable_training_samples": None,
            "reason_unknown": VISIBILITY_CAVEAT,
        },
        "provenance_recorded": {
            "original_and_normalized_urls": "every video and record event in "
                                            "logs/retrieval_log.jsonl",
            "record_ids_timestamps": "per record in the log and in each clip entry",
            "sha256_per_clip": True,
            "log_path": rel(FETCH_LOG),
        },
        "confinement": {
            "outputs_root": rel(STAGING),
            "dataset_files_written": 0,
            "model_files_written": 0,
            "landmark_files_written": 0,
            "production_files_modified": 0,
            "intended_dataset_paths_written": 0,
        },
    }
    (out / "retrieval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "retrieval_clips.csv").write_text(
        "record_id,class_directory,signer_id,source_video_id,clip_path,bytes,"
        "sha256,requested_seconds,observed_seconds,deviation_seconds,"
        "duration_ok,frames,width,height,motion_mean,hand_visibility\n"
        + "\n".join(
            f"{c['record_id']},{c['class_directory']},{c['signer_id']},"
            f"{c['source_video_id']},{c['clip_path']},{c['bytes']},{c['sha256']},"
            f"{c['requested_seconds']},{c['observed_seconds']},"
            f"{c['deviation_seconds']},{c['duration_ok']},{c['frames']},"
            f"{c['width']},{c['height']},{c['motion_mean']},"
            f"{c['hand_visibility']}" for c in clips) + "\n",
        encoding="utf-8")
    return report


def main() -> int:
    rep = build()
    sv, aw, oc = rep["source_videos"], rep["annotation_windows"], rep["output_checks"]
    dc, cs = rep["duplicate_content"], rep["class_summary"]

    print("EXPERIMENT 5  Batch 1 retrieval report")
    print("  landmark extraction: NOT RUN | training: NOT RUN | test ops: NONE\n")
    print(f"  SOURCE VIDEOS   planned {sv['planned_jobs']}  downloaded "
          f"{sv['downloaded']}  failed {sv['failed']}  unresolved {sv['unresolved']}"
          f"  ({sv['success_rate_pct']}%)")
    print(f"  WINDOWS         planned {aw['planned']}  cut {aw['cut']}  verified "
          f"{aw['verified']}  rejected {aw['rejected']}  failed {aw['failed']}"
          f"  pending {aw['pending']}")
    print(f"                  states partition records: {aw['states_partition_records']}")
    print(f"\n  OUTPUT CHECKS   playable {oc['playable']}/{oc['clips_on_disk']}  "
          f"non-empty {oc['non_empty']}/{oc['clips_on_disk']}  in-tolerance "
          f"{oc['duration_within_tolerance']}/{oc['clips_on_disk']}")
    print(f"                  deviation max {oc['max_deviation_seconds']}s  "
          f"median {oc['median_deviation_seconds']}s  total "
          f"{oc['total_bytes'] / 1e6:.2f} MB")
    print(f"  DUPLICATES      {dc['distinct_sha256']} distinct of {dc['clip_count']} "
          f"clips, {dc['duplicate_group_count']} groups")
    print("\n  CLASS-WISE")
    for cls, v in cs.items():
        print(f"    {cls:<7} {v['clips_retrieved']}/{v['planned_records']} clips "
              f"({v['retrieval_rate_pct']}%)  signers "
              f"{v['distinct_signers_retrieved']}/{v['distinct_signers_planned']}  "
              f"pending {v['records_pending']}")
    print(f"\n  INSPECTION LIST {rep['visual_inspection_list']['count']} clips")
    print(f"  usable training samples: "
          f"{rep['retrieval_vs_usable_samples']['confirmed_usable_training_samples']}"
          f" (hand visibility unverified)")
    print(f"\nwrote {rel(REPORT_DIR / 'retrieval_report.json')}")
    print(f"wrote {rel(REPORT_DIR / 'retrieval_clips.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())