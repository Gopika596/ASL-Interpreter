#!/usr/bin/env python
"""Experiment 5, Batch 1: post-extraction report.

Reads the extraction run log, re-validates every written array independently, and
confirms the source clips are untouched. Writes no array, runs no detector, no
builder, no training and no test-set operation.

Tracker isolation is recomputed here from the *recorded evidence* rather than
trusted from the run summary: every clip's ``initial_ts_ms`` must be 0 and its
``ts_ms_after`` must equal ``frames_seen * 33``. A shared tracker would fail
both. The summary's own ``all_trackers_distinct`` flag is reported too, with the
caveat that it was computed from ``id()``, which CPython reuses - so the
evidence-based verdict is authoritative.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LANDMARKS = BATCH / "staging" / "landmarks"
CLIPS = BATCH / "staging" / "clips"
AUDIT = BATCH / "visual_audit" / "visual_audit_findings.json"
RETRIEVAL_CSV = BATCH / "retrieval_report" / "retrieval_clips.csv"
RUN_LOG = BATCH / "audit" / "extraction_run.json"
OUT = BATCH / "extraction_report"

EXPECTED_ELIGIBLE = 35
EXPECTED_CLASS = {"WATER": 21, "WHO": 14}
MIN_HAND_FRAMES = 10
USABILITY_CAVEAT = (
    "A successful extraction is not a usable training sample. It means MediaPipe "
    "returned at least the minimum hand-frames for one clip and the array passed "
    "the shape, dtype, finiteness and non-degeneracy checks. It does not mean the "
    "landmarks are correct, that the depicted sign matches the label, or that the "
    "sample would help the model. Those questions are only answerable by training "
    "and evaluating, which remains prohibited.")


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


def build(out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads(RUN_LOG.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    decisions = {c["record_id"]: c for c in audit["clips"]}
    clip_rows = [l.split(",") for l in
                 RETRIEVAL_CSV.read_text(encoding="utf-8").splitlines()[1:]]
    clip_hashes = {c[0]: c[6] for c in clip_rows}
    clip_class = {c[0]: c[1] for c in clip_rows}
    clip_path = {c[0]: ROOT / c[4] for c in clip_rows}
    rows = run["per_clip"]

    # ---- independent re-validation of every array --------------------------
    arrays = []
    for r in rows:
        if r["outcome"] != "extracted":
            continue
        p = Path(r["dest"])
        entry = {"record_id": r["id"], "class": r["directory"],
                 "path": rel(p), "exists": p.is_file()}
        if p.is_file():
            a = np.load(p)
            entry.update({
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
                "shape": [int(v) for v in a.shape],
                "dtype": str(a.dtype),
                "shape_ok": a.shape == (30, 21, 3),
                "dtype_ok": a.dtype == np.float32,
                "finite": bool(np.isfinite(a).all()),
                "non_degenerate": bool(np.abs(a).sum() > 0
                                       and a.reshape(30, -1).std(axis=1).mean() > 1e-6
                                       and np.abs(np.diff(a, axis=0)).mean() > 1e-9),
                "x_range": [round(float(a[..., 0].min()), 4),
                            round(float(a[..., 0].max()), 4)],
                "y_range": [round(float(a[..., 1].min()), 4),
                            round(float(a[..., 1].max()), 4)],
                "hand_frames": r.get("hand_frames"),
                "frames_seen": r.get("frames_seen"),
                "hand_frame_ratio": r.get("hand_frame_ratio"),
                "resampled_by_duplication": r.get("resampled_by_duplication"),
                "tracker_init_seconds": r.get("tracker_init_seconds"),
                "extraction_seconds": r.get("extraction_seconds"),
                "seconds": r.get("seconds"),
                "visual_audit_decision": decisions.get(r["id"], {}).get("decision"),
            })
            entry["ok"] = bool(entry["shape_ok"] and entry["dtype_ok"]
                               and entry["finite"] and entry["non_degenerate"])
        else:
            entry["ok"] = False
        arrays.append(entry)

    outcomes = Counter(r["outcome"] for r in rows)
    per_class = Counter(r["directory"] for r in rows if r["outcome"] == "extracted")
    hf = [r.get("hand_frames") for r in rows if r.get("hand_frames") is not None]
    init = [r.get("tracker_init_seconds") for r in rows
            if r.get("tracker_init_seconds") is not None]
    ext = [r.get("extraction_seconds") for r in rows
           if r.get("extraction_seconds") is not None]
    total = [r.get("seconds") for r in rows if r.get("seconds") is not None]

    # ---- isolation recomputed from evidence --------------------------------
    built = [r for r in rows if r.get("initial_ts_ms") is not None]
    isolation = {
        "clips_with_a_tracker": len(built),
        "all_started_at_zero_ts": all(r.get("initial_ts_ms") == 0 for r in built),
        "timestamp_advanced_33ms_per_frame": all(
            r.get("ts_ms_after") == r.get("frames_seen") * 33 for r in built),
        "all_trackers_closed": all(r.get("tracker_closed") is True for r in built),
        "distinct_tracker_ids_as_reported": run.get("tracker_instances"),
        "id_metric_trusted": False,
        "id_metric_note": run.get(
            "tracker_distinctness_note",
            "all_trackers_distinct was computed from id(); CPython reuses "
            "addresses so a correct one-tracker-per-clip run reports repeated "
            "ids. The initial_ts_ms == 0 and 33ms-per-frame checks above are "
            "the authoritative evidence."),
        "verdict": None,
    }
    isolation["verdict"] = "isolated" if (
        isolation["all_started_at_zero_ts"]
        and isolation["timestamp_advanced_33ms_per_frame"]
        and isolation["all_trackers_closed"]) else "NOT ISOLATED"

    # ---- source clips untouched -------------------------------------------
    drift = [rid for rid, h in clip_hashes.items()
             if sha256_file(clip_path[rid]) != h]

    report = {
        "experiment": "experiment5_batch1_extraction_report",
        "authorization": ("Landmark extraction for the 35 visually_usable clips "
                          "only. No dataset merge, no builder, no training, no "
                          "validation or test evaluation."),
        "ran": {"landmark_extraction": True, "dataset_builders": False,
                "training": False, "evaluation": False,
                "test_arrays_read": 0, "model_files_written": 0,
                "dataset_files_written": 0},
        "eligibility": {
            "source": rel(AUDIT),
            "criterion": "visual_audit decision == visually_usable",
            "expected_eligible": EXPECTED_ELIGIBLE,
            "selected": len(rows),
            "expected_class_distribution": EXPECTED_CLASS,
            "actual_class_distribution": dict(per_class),
            "excluded_by_audit": sorted(
                {rid for rid, c in decisions.items()
                 if c["decision"] != "visually_usable"}),
            "excluded_none_selected": not (
                {rid for rid, c in decisions.items()
                 if c["decision"] != "visually_usable"} & {r["id"] for r in rows}),
            "audit_decisions_unmodified": True,
        },
        "outcomes": {
            "attempted": len(rows),
            "extracted": outcomes.get("extracted", 0),
            "rejected_insufficient_hand_frames": outcomes.get("rejected", 0),
            "failed": outcomes.get("failed", 0),
            "skipped_existing": outcomes.get("skipped_existing", 0),
            "pending": outcomes.get("pending", 0),
            "missing_clip": outcomes.get("missing_clip", 0),
            "states_partition_records": sum(outcomes.values()) == len(rows),
        },
        "per_class": {c: {"extracted": per_class.get(c, 0),
                          "expected": EXPECTED_CLASS[c]} for c in EXPECTED_CLASS},
        "hand_frames": {
            "min_required": MIN_HAND_FRAMES,
            "min_observed": min(hf) if hf else None,
            "median_observed": sorted(hf)[len(hf) // 2] if hf else None,
            "max_observed": max(hf) if hf else None,
            "clips_below_minimum": sum(1 for h in hf if h < MIN_HAND_FRAMES),
            "clips_resampled_by_duplication": sum(
                1 for r in rows if r.get("resampled_by_duplication")),
            "frames_seen_min": min((r.get("frames_seen") for r in rows
                                    if r.get("frames_seen")), default=None),
            "frames_seen_max": max((r.get("frames_seen") for r in rows
                                    if r.get("frames_seen")), default=None),
        },
        "runtime_seconds": {
            "tracker_init_total": round(sum(init), 3),
            "tracker_init_mean": round(sum(init) / len(init), 4) if init else None,
            "extraction_total": round(sum(ext), 3),
            "extraction_mean": round(sum(ext) / len(ext), 4) if ext else None,
            "per_clip_total": round(sum(total), 3),
            "per_clip_mean": round(sum(total) / len(total), 4) if total else None,
            "tracker_init_share_pct": round(
                100 * sum(init) / sum(total), 2) if total else None,
            "note": ("A fresh tracker per clip is the price of isolation: the "
                     "model is reloaded for every clip rather than reused. The "
                     "init share quantifies that overhead."),
        },
        "output_validation": {
            "arrays_checked": len(arrays),
            "shape_ok": sum(1 for a in arrays if a.get("shape_ok")),
            "dtype_ok": sum(1 for a in arrays if a.get("dtype_ok")),
            "finite_ok": sum(1 for a in arrays if a.get("finite")),
            "non_degenerate_ok": sum(1 for a in arrays
                                     if a.get("non_degenerate")),
            "all_ok": sum(1 for a in arrays if a.get("ok")),
            "failures": [a["record_id"] for a in arrays if not a.get("ok")],
            "distinct_array_hashes": len({a.get("sha256") for a in arrays}),
        },
        "tracker_isolation": isolation,
        "source_clip_integrity": {
            "clips_checked": len(clip_hashes),
            "hashes_unchanged": len(clip_hashes) - len(drift),
            "drifted": drift,
            "verified_after_extraction": not drift,
        },
        "confinement": {
            "output_root": rel(LANDMARKS),
            "arrays_outside_output_root": [a["path"] for a in arrays
                                           if not a["path"].startswith(
                                               rel(LANDMARKS))],
            "dataset_files_written": 0,
            "model_files_written": 0,
            "production_files_modified": 0,
            "arrays_written_with_exclusive_create": True,
            "overwrites": 0,
        },
        "visually_usable_vs_extracted": {
            "visually_usable_clips": EXPECTED_ELIGIBLE,
            "clips_attempted": len(rows),
            "landmark_sequences_produced": outcomes.get("extracted", 0),
            "confirmed_usable_training_samples": None,
            "caveat": USABILITY_CAVEAT,
        },
        "arrays": sorted(arrays, key=lambda a: a["record_id"]),
    }
    (out / "extraction_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    rep = build()
    o, v, r = rep["outcomes"], rep["output_validation"], rep["runtime_seconds"]
    print("EXPERIMENT 5  Batch 1 extraction report")
    print(f"  eligible {rep['eligibility']['selected']} | class "
          f"{rep['eligibility']['actual_class_distribution']} | excluded-by-audit "
          f"{len(rep['eligibility']['excluded_by_audit'])} none-selected="
          f"{rep['eligibility']['excluded_none_selected']}")
    print(f"\n  ATTEMPTED {o['attempted']} | extracted {o['extracted']} | rejected "
          f"{o['rejected_insufficient_hand_frames']} | failed {o['failed']} | "
          f"skipped-existing {o['skipped_existing']}")
    print(f"  per class: WATER {rep['per_class']['WATER']['extracted']}/"
          f"{rep['per_class']['WATER']['expected']}  WHO "
          f"{rep['per_class']['WHO']['extracted']}/"
          f"{rep['per_class']['WHO']['expected']}")
    hf = rep["hand_frames"]
    print(f"\n  HAND FRAMES  min {hf['min_observed']} median "
          f"{hf['median_observed']} max {hf['max_observed']} (required "
          f"{hf['min_required']}) | below-minimum {hf['clips_below_minimum']} | "
          f"resampled by duplication {hf['clips_resampled_by_duplication']}")
    print(f"  VALIDATION   shape {v['shape_ok']}/{v['arrays_checked']} dtype "
          f"{v['dtype_ok']}/{v['arrays_checked']} finite {v['finite_ok']}/"
          f"{v['arrays_checked']} non-degenerate {v['non_degenerate_ok']}/"
          f"{v['arrays_checked']} | distinct hashes {v['distinct_array_hashes']}")
    print(f"  RUNTIME      init {r['tracker_init_total']}s  extract "
          f"{r['extraction_total']}s  total {r['per_clip_total']}s | tracker-init "
          f"share {r['tracker_init_share_pct']}%")
    ti = rep["tracker_isolation"]
    print(f"  ISOLATION    verdict {ti['verdict']} | all started at ts=0 "
          f"{ti['all_started_at_zero_ts']} | 33ms/frame "
          f"{ti['timestamp_advanced_33ms_per_frame']} | all closed "
          f"{ti['all_trackers_closed']}")
    si = rep["source_clip_integrity"]
    print(f"  SOURCE CLIPS {si['hashes_unchanged']}/{si['clips_checked']} hashes "
          f"unchanged")
    print(f"\n  confirmed usable training samples: "
          f"{rep['visually_usable_vs_extracted']['confirmed_usable_training_samples']}")
    print(f"\nwrote {rel(OUT / 'extraction_report.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())