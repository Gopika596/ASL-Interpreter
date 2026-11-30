#!/usr/bin/env python
"""Experiment 6: extract landmarks for the retrieved clips.

Uses the Experiment 5 tracker-isolated adapter. Each clip gets a **fresh**
MediaPipe ``HandTracker``, closed in a ``finally``, so VIDEO-mode tracking state
and the ``_ts_ms`` counter cannot cross a clip boundary. Fresh trackers also reset
``_ts_ms`` to 0, so every clip presents 33ms, 66ms, ... - strictly increasing,
which is what VIDEO mode requires.

Nothing is reimplemented: ``CountingTracker``, ``validate_array`` and
``extract_one`` are imported from ``experiment5.extract_batch1``, and the
production ``_sample_landmarks`` is what actually samples frames. Only the input
and output roots differ, and every output stays under this experiment's staging
tree.

Production behaviour inherited unchanged and therefore *not* corrected here: the
minimum-hand-frame rejection rule (``max(5, 30 // 3) == 10``) and the
``np.linspace`` resampling that **duplicates** frames when fewer than 30
hand-frames survive. Nothing is fabricated: a rejected clip yields no array.

Labels here are metadata-derived from the MS-ASL annotation record, exactly as in
Experiment 5. No model is trained or evaluated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment5 import execution_mode as em  # noqa: E402
from ml_pipeline.training.experiment5.extract_batch1 import (  # noqa: E402
    CountingTracker, RESAMPLING_NOTE, default_tracker_factory, extract_one,
    validate_array)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_signer_acquisition"
CLIPS = OUT / "staging" / "clips"
LANDMARKS = OUT / "staging" / "landmarks"
PLAN_JSON = OUT / "acquisition_plan.json"
RETRIEVAL_LOG = OUT / "logs" / "retrieval_log.jsonl"
RUN_JSON = OUT / "logs" / "extraction_run.json"
SEQUENCE_LENGTH = 30


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def assert_staging(path: Path) -> Path:
    """Refuse to write outside this experiment's staging tree."""
    from ml_pipeline.training.experiment5.safe_cleanup import _resolve
    p = _resolve(path)
    staging = _resolve(LANDMARKS)
    if not p.is_relative_to(staging):
        raise SystemExit(f"refusing to write outside staging: {p}\n"
                         f"  staging: {staging}")
    return p


def retrieved_records() -> list:
    """Records the retrieval actually cut, from the retrieval log."""
    out = []
    for line in RETRIEVAL_LOG.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e["kind"] == "record" and e["outcome"] == "cut":
            out.append(e)
    out.sort(key=lambda e: e["record_id"])
    return out


def run(execute: bool = False, tracker_factory=None) -> dict:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    recs = retrieved_records()
    results, trackers = [], []
    for e in recs:
        clip = ROOT / e["clip_path"]
        dest = assert_staging(LANDMARKS / "train" / e["class_directory"]
                              / f"{e['record_id']}.npy")
        if not execute:
            results.append({"record_id": e["record_id"],
                            "class_directory": e["class_directory"],
                            "signer_id": e["signer_id"], "outcome": "pending",
                            "array_written": False})
            continue
        if not clip.is_file():
            results.append({"record_id": e["record_id"],
                            "class_directory": e["class_directory"],
                            "outcome": "missing_clip", "array_written": False})
            continue
        rec = extract_one(clip, dest, SEQUENCE_LENGTH,
                          lambda: CountingTracker(
                              (tracker_factory or default_tracker_factory)()))
        rec.update({"record_id": e["record_id"],
                    "class_directory": e["class_directory"],
                    "signer_id": e["signer_id"],
                    "source_video_id": e["source_video_id"],
                    "source_video_url": e["original_url"],
                    "clip_path": e["clip_path"]})
        trackers.append(rec.get("tracker_id"))
        results.append(rec)

    built = [r for r in results if r.get("initial_ts_ms") is not None]
    summary = {
        "experiment": "experiment6a_signer_diversity_extraction",
        "executed": execute,
        "trained": False,
        "evaluated": False,
        "pretrained_anything": False,
        "msasl_pretrained_weights_used": False,
        "sequence_length": SEQUENCE_LENGTH,
        "clips_offered": len(recs),
        "outcomes": dict(sorted(Counter(r["outcome"] for r in results).items())),
        "arrays_written": sum(1 for r in results if r.get("array_written")),
        "production_sampler": "ml_pipeline.preprocessing.prepare_dataset."
                              "_sample_landmarks (unmodified)",
        "tracker_isolation": {
            "fresh_tracker_per_clip": True,
            "all_started_at_zero_ts": bool(built) and all(
                r.get("initial_ts_ms") == 0 for r in built),
            "timestamp_advanced_33ms_per_frame": bool(built) and all(
                r.get("ts_ms_after") == r.get("frames_seen") * 33
                for r in built),
            "all_trackers_closed": bool(built) and all(
                r.get("tracker_closed") is True for r in built),
            "distinct_tracker_objects": len({id(t) for t in trackers}),
            "note": "id() is reported for information only; CPython reuses "
                    "addresses. The timestamp checks above are the evidence.",
        },
        "resampling": RESAMPLING_NOTE,
        "min_hand_frames_required": max(5, SEQUENCE_LENGTH // 3),
        "labels": "metadata-derived from the MS-ASL annotation record; not "
                  "independently verified per clip (as in Experiment 5)",
        "staging_output_root": rel(LANDMARKS),
        "per_clip": results,
    }
    if execute:
        OUT.joinpath("logs").mkdir(parents=True, exist_ok=True)
        RUN_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                            encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    em.add_execute_arguments(ap, "run landmark extraction")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    execute, _ = em.resolve_execute(sys.argv[1:])

    print("EXPERIMENT 6A  landmark extraction", flush=True)
    print(f"  clips   {CLIPS}", flush=True)
    print(f"  output  {LANDMARKS}", flush=True)
    print(f"  MODE    {'EXECUTE' if execute else 'DRY RUN'}", flush=True)
    s = run(execute=execute)
    print(f"\n  clips offered {s['clips_offered']}  outcomes {s['outcomes']}")
    print(f"  arrays written {s['arrays_written']}")
    if execute:
        ti = s["tracker_isolation"]
        print(f"  isolation: zero-ts {ti['all_started_at_zero_ts']}  "
              f"33ms/frame {ti['timestamp_advanced_33ms_per_frame']}  "
              f"all closed {ti['all_trackers_closed']}")
        print(f"\nlog: {rel(RUN_JSON)}")
    else:
        print("\nDRY RUN COMPLETE - no model loaded, nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())