#!/usr/bin/env python
"""Experiment 5, Batch 1: tracker-isolated landmark extraction adapter.

Why this exists
---------------
``ml_pipeline/preprocessing/prepare_dataset.py::extract_landmarks`` constructs a
single ``HandTracker`` **outside** its record loop::

    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    for number, record in enumerate(records, start=1):
        ...
        sequence = _sample_landmarks(source, tracker, sequence_length)

``HandTracker`` wraps a MediaPipe ``HandLandmarker`` in ``RunningMode.VIDEO``,
which carries tracking state between calls, and its timestamp counter
(``_ts_ms``) only ever increases. So in that loop:

* clip N's first frame is detected using clip N-1's tracking state, and
* ``_ts_ms`` accumulates across every clip in the run.

Both make the 50 Batch 1 samples mutually dependent, which would confound a
comparison against the existing dataset.

The design
----------
Reuse the production resampling logic **unmodified** and replace only the tracker
*lifecycle*:

* ``_sample_landmarks`` is imported from the production module, so the
  minimum-hand-frame rejection rule and the ``np.linspace`` resampling are
  identical to the existing pipeline **by construction**, not by re-implementation.
* A **fresh tracker is constructed for every clip** and closed in a ``finally``,
  so state cannot cross a clip boundary and a failure cannot contaminate the next
  clip.
* A fresh tracker also resets ``_ts_ms`` to 0, so each clip presents
  33 ms, 66 ms, ... - strictly increasing, which is what VIDEO mode requires.

Isolation is achieved **without modifying any production file**: the adapter
imports production symbols and constructs a production class per clip.

Honesty about cost
------------------
Constructing a ``HandTracker`` reloads the landmarker model. For 50 clips that
is 50 model loads. That cost is the price of isolation and is not optimised away
here, because caching the detector is exactly what reintroduces shared state.
Measured per-clip wall time is reported in the run log so the trade-off is
visible rather than assumed.

Nothing is inferred
-------------------
A clip with fewer than ``max(5, sequence_length // 3)`` detected hand-frames is
**rejected**: no array is written, and no landmarks are fabricated, interpolated
or zero-filled to make up the shortfall. Frames in which no hand is detected are
dropped by the production sampler before resampling, which can collapse temporal
gaps; that behaviour is inherited unchanged and is documented, not corrected.

``--dry-run`` is the default and loads no model, opens no video and writes
nothing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment5.execution_mode import (  # noqa: E402
    add_execute_arguments, resolve_execute)

ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
PLAN_JSON = BATCH_DIR / "batch1_plan.json"
ADAPTER_MANIFEST = BATCH_DIR / "preflight" / "extraction_adapter_manifest.json"
AUDIT_DIR = BATCH_DIR / "audit"
OUT_LANDMARKS = BATCH_DIR / "staging" / "landmarks"
LOG_JSON = AUDIT_DIR / "extraction_run.json"

#: Monotonic construction counter. ``id()`` is NOT usable for this: CPython
#: reuses addresses after an object is freed, so a correct run that creates and
#: discards one tracker per clip reports *repeated* ids and a false "not
#: distinct" verdict.
_TRACKER_SEQ = itertools.count(1)

MIN_HANDS = 1
DET_CONF = 0.5
TRACK_CONF = 0.5
DEFAULT_SEQUENCE_LENGTH = 30

RESAMPLING_NOTE = (
    "Production _sample_landmarks is reused verbatim. Frames without a detected "
    "hand are dropped BEFORE resampling, so temporal gaps collapse silently. If "
    "fewer than max(5, sequence_length // 3) hand-frames survive, the clip is "
    "rejected and NO array is written. Otherwise exactly sequence_length frames "
    "are produced by np.linspace(...).round() index resampling, which DUPLICATES "
    "frames whenever the surviving count is below sequence_length. Output is "
    "float32 raw (T, 21, 3); normalisation happens later in the trainer.")


def rel(p) -> str:
    """Repo-relative path when possible, absolute otherwise.

    A custom staging root may live outside the repository (tests use a temp
    directory), and this must not raise just because a log line wanted a short
    form.
    """
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


# --------------------------------------------------------------------------- #
# Tracker lifecycle                                                             #
# --------------------------------------------------------------------------- #
def default_tracker_factory():
    """Construct a fresh production HandTracker.

    Import is deferred so that `--dry-run` never touches MediaPipe or loads the
    model asset.
    """
    from app.ml.landmarks import HandTracker
    return HandTracker(max_hands=MIN_HANDS, det_conf=DET_CONF,
                       track_conf=TRACK_CONF)


def _timestamp_evidence(tracker) -> dict:
    """Read whatever lifecycle evidence the tracker exposes, defensively."""
    return {
        "tracker_id": id(tracker),
        "tracker_type": type(tracker).__name__,
        "initial_ts_ms": int(getattr(tracker, "_ts_ms", -1)),
    }


class CountingTracker:
    """Delegating wrapper that tallies frames and detected hand-frames.

    The production sampler returns only the resampled array, so the surviving
    hand-frame count is otherwise unobservable - and that count is what decides
    whether a clip was resampled by duplication or passed through cleanly.
    Wrapping is preferable to re-implementing the sampler: no production code is
    touched, and the tally is read from the real calls the sampler makes.
    """

    def __init__(self, inner):
        self._inner = inner
        self.frames_seen = 0
        self.hand_frames = 0
        self.tracker_seq = next(_TRACKER_SEQ)

    def process(self, frame):
        lms, result = self._inner.process(frame)
        self.frames_seen += 1
        if lms is not None and getattr(lms, "shape", None) == (21, 3):
            self.hand_frames += 1
        return lms, result

    def close(self):
        return self._inner.close()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def validate_array(path: Path, sequence_length: int = 30) -> dict:
    """Shape, dtype, finiteness and non-degeneracy of a written array.

    ``non_degenerate`` guards against a silently useless array: all-zero output,
    a frozen constant sequence, or coordinates wildly outside the normalised
    image domain all pass a naive "file exists" check.
    """
    import numpy as np
    out = {"path": str(path)}
    try:
        arr = np.load(path)
    except Exception as exc:                        # noqa: BLE001
        return {**out, "loaded": False, "ok": False,
                "reason": f"{type(exc).__name__}: {exc}"}
    out["loaded"] = True
    out["shape"] = [int(v) for v in arr.shape]
    out["dtype"] = str(arr.dtype)
    out["shape_ok"] = arr.shape == (sequence_length, 21, 3)
    out["dtype_ok"] = arr.dtype == np.float32
    out["finite"] = bool(np.isfinite(arr).all())
    out["all_zero"] = bool(np.abs(arr).sum() == 0.0)
    out["max_abs"] = float(np.abs(arr).max())
    out["mean_abs"] = float(np.abs(arr).mean())
    out["per_frame_std_mean"] = float(arr.reshape(arr.shape[0], -1).std(axis=1).mean())
    # a frozen sequence has near-zero motion between frames
    out["interframe_motion"] = float(np.abs(np.diff(arr, axis=0)).mean())
    out["in_domain"] = bool(arr.min() >= -0.5 and arr.max() <= 2.0)
    out["non_degenerate"] = bool(
        not out["all_zero"]
        and out["per_frame_std_mean"] > 1e-6
        and out["interframe_motion"] > 1e-9
    )
    out["ok"] = bool(out["shape_ok"] and out["dtype_ok"] and out["finite"]
                     and out["non_degenerate"])
    if not out["shape_ok"]:
        out["reason"] = f"shape {out['shape']} != ({sequence_length}, 21, 3)"
    elif not out["dtype_ok"]:
        out["reason"] = f"dtype {out['dtype']} != float32"
    elif not out["finite"]:
        out["reason"] = "array contains NaN or inf"
    elif not out["non_degenerate"]:
        out["reason"] = (f"degenerate content: all_zero={out['all_zero']} "
                         f"frame_std={out['per_frame_std_mean']:.3e} "
                         f"motion={out['interframe_motion']:.3e}")
    return out


def extract_one(clip: Path, dest: Path, sequence_length: int,
                tracker_factory) -> dict:
    """Extract one clip with a private tracker lifecycle.

    The tracker is constructed fresh, used, and closed in a ``finally`` - so an
    exception, a rejected clip, or an unwritable destination all still close it.
    The next clip constructs its own, so nothing can leak across the boundary.
    """
    from ml_pipeline.preprocessing.prepare_dataset import _sample_landmarks

    rec = {"clip": str(clip), "dest": str(dest),
           "sequence_length": sequence_length}
    tracker = None
    started = time.perf_counter()
    try:
        t0 = time.perf_counter()
        tracker = tracker_factory()
        rec["tracker_init_seconds"] = round(time.perf_counter() - t0, 3)
        rec.update(_timestamp_evidence(tracker))
        # Derived, not asserted: a fresh tracker starts its counter at zero, so a
        # shared tracker would show a non-zero initial timestamp here.
        rec["tracker_fresh"] = rec.get("initial_ts_ms") == 0
        rec["tracker_seq"] = getattr(tracker, "tracker_seq", None)
        t1 = time.perf_counter()
        sequence = _sample_landmarks(clip, tracker, sequence_length)
        rec["extraction_seconds"] = round(time.perf_counter() - t1, 3)
        rec["ts_ms_after"] = int(getattr(tracker, "_ts_ms", -1))
        rec["tracker_closed"] = False
        rec["frames_seen"] = getattr(tracker, "frames_seen", None)
        rec["hand_frames"] = getattr(tracker, "hand_frames", None)
        if rec["hand_frames"] is not None:
            rec["hand_frame_ratio"] = round(
                rec["hand_frames"] / rec["frames_seen"], 4) \
                if rec["frames_seen"] else None
            rec["min_hand_frames_required"] = max(5, sequence_length // 3)
            # production resamples to exactly `sequence_length` by index, so any
            # shortfall below it is made up by duplicating frames
            rec["resampled_by_duplication"] = rec["hand_frames"] < sequence_length
            rec["duplication_factor"] = (
                round(sequence_length / rec["hand_frames"], 3)
                if rec["hand_frames"] else None)
        if sequence is None:
            rec.update(outcome="rejected",
                       detail="fewer than max(5, sequence_length // 3) hand-frames; "
                              "no array written and nothing fabricated",
                       array_written=False)
            return rec
        if sequence.shape != (sequence_length, 21, 3):
            rec.update(outcome="failed",
                       detail=f"unexpected shape {sequence.shape}",
                       array_written=False)
            return rec
        if sequence.dtype != np.float32:
            sequence = sequence.astype(np.float32)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            rec.update(outcome="skipped_existing",
                       detail="destination already present; not overwritten",
                       array_written=False)
            return rec
        # O_EXCL semantics: never truncate an existing array.
        with open(dest, "xb") as fh:
            np.save(fh, sequence)
        rec.update(outcome="extracted", array_written=True,
                   shape=list(sequence.shape), dtype=str(sequence.dtype),
                   bytes=dest.stat().st_size,
                   validation=validate_array(dest, sequence_length))
        return rec
    except Exception as exc:                      # noqa: BLE001
        rec.update(outcome="failed", detail=f"{type(exc).__name__}: {exc}",
                   array_written=False)
        return rec
    finally:
        if tracker is not None:
            try:
                tracker.close()
                rec["tracker_closed"] = True
            except Exception as exc:              # noqa: BLE001
                rec["tracker_close_error"] = f"{type(exc).__name__}: {exc}"
        rec["seconds"] = round(time.perf_counter() - started, 3)


# --------------------------------------------------------------------------- #
# Output safety                                                                 #
# --------------------------------------------------------------------------- #
def assert_staging_output(path: Path) -> Path:
    """Refuse to write anywhere except this batch's staging tree.

    The authoritative rule is positive: the destination must resolve to a
    descendant of ``OUT_LANDMARKS``. The denylist is belt-and-braces for the
    trees that must never receive a write even if staging were misconfigured.
    It deliberately does **not** include the project root or ``ml_pipeline/
    models``, because the staging tree legitimately lives inside them.
    """
    from ml_pipeline.training.experiment5.safe_cleanup import (
        DATASETS_DIR, LEDGER_DIR, TRAJECTORY_DIR, _resolve)
    p = _resolve(path)
    staging = _resolve(OUT_LANDMARKS)
    if not p.is_relative_to(staging):
        raise SystemExit(
            f"refusing to write outside the batch staging tree.\n"
            f"  destination: {p}\n  staging    : {staging}")
    for prot in (DATASETS_DIR, TRAJECTORY_DIR, LEDGER_DIR, ROOT / "app",
                 ROOT / "docs", ROOT / "tests"):
        rp = _resolve(prot)
        if p == rp or p.is_relative_to(rp):
            raise SystemExit(f"refusing to write inside protected path {rp}")
        if rp.is_relative_to(staging):
            raise SystemExit(
                f"staging tree {staging} overlaps protected path {rp}; refusing")
    return p


# --------------------------------------------------------------------------- #
# Run                                                                           #
# --------------------------------------------------------------------------- #
def load_adapter_manifest() -> dict:
    if not ADAPTER_MANIFEST.is_file():
        raise SystemExit(f"adapter manifest not found: {ADAPTER_MANIFEST}")
    return json.loads(ADAPTER_MANIFEST.read_text(encoding="utf-8"))


AUDIT_FINDINGS = BATCH_DIR / "visual_audit" / "visual_audit_findings.json"
EXPECTED_ELIGIBLE = 35
EXPECTED_CLASS_COUNTS = {"WATER": 21, "WHO": 14}
EXCLUDED_DECISIONS = ("uncertain", "visually_rejected")
EXPECTED_EXCLUDED = 4


def select_eligible(manifest: dict, findings_path: Path = AUDIT_FINDINGS) -> list:
    """Records marked ``visually_usable`` by the visual audit, in plan order.

    The audit is the authority on eligibility. Three kinds of record are kept out:
    anything the audit ruled ``uncertain`` or ``visually_rejected``, and anything
    the audit never saw because its clip was never retrieved (link rot). The
    expected totals are asserted so a changed or partial audit cannot silently
    alter the extraction set.
    """
    if not findings_path.is_file():
        raise SystemExit(f"visual audit findings not found: {findings_path}")
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    rows = {c["record_id"]: c for c in findings["clips"]}
    eligible, excluded, unaudited = [], [], []
    for r in manifest["records"]:
        c = rows.get(r["id"])
        if c is None:
            unaudited.append(r["id"])       # clip never retrieved; nothing to audit
        elif c["decision"] == "visually_usable":
            eligible.append(r)
        elif c["decision"] in EXCLUDED_DECISIONS:
            excluded.append((r["id"], c["decision"]))
        else:
            raise SystemExit(f"unknown audit decision {c['decision']!r} "
                             f"for {r['id']}")

    ids = [r["id"] for r in eligible]
    problems = []
    if len(ids) != EXPECTED_ELIGIBLE:
        problems.append(f"expected {EXPECTED_ELIGIBLE} eligible records, "
                        f"selected {len(ids)}")
    if len(set(ids)) != len(ids):
        problems.append("eligible record ids are not unique")
    counts = {}
    for r in eligible:
        counts[r["directory"]] = counts.get(r["directory"], 0) + 1
    if counts != EXPECTED_CLASS_COUNTS:
        problems.append(f"class distribution {counts} != "
                        f"expected {EXPECTED_CLASS_COUNTS}")
    excl_ids = {i for i, _ in excluded}
    overlap = excl_ids & set(ids)
    if overlap:
        problems.append(f"excluded records were selected: {sorted(overlap)}")
    if len(excluded) != EXPECTED_EXCLUDED:
        problems.append(f"expected {EXPECTED_EXCLUDED} audit-excluded records, "
                        f"found {len(excluded)}")
    if problems:
        raise SystemExit("eligibility assertion failed:\n  - "
                         + "\n  - ".join(problems))
    return eligible


def plan_records(manifest: dict, clips_root: Path, out_root: Path,
                 records: list | None = None) -> list:
    source = records if records is not None else manifest["records"]
    return [{"id": r["id"], "directory": r["directory"],
             "clip": clips_root / "train" / r["directory"] / f"{r['id']}.mp4",
             "dest": out_root / "train" / r["directory"] / f"{r['id']}.npy",
             "selection_rank": r.get("selection_rank")}
            for r in sorted(source, key=lambda r: r.get("selection_rank") or 0)]


def run(execute: bool = False, tracker_factory=None, clips_root: Path | None = None,
        out_root: Path | None = None, sequence_length: int | None = None,
        limit: int | None = None, only_usable: bool = True) -> dict:
    manifest = load_adapter_manifest()
    seq_len = sequence_length or int(manifest.get("sequence_length",
                                                 DEFAULT_SEQUENCE_LENGTH))
    clips_root = clips_root or (BATCH_DIR / "staging" / "clips")
    out_root = out_root or OUT_LANDMARKS

    eligible = None
    if only_usable:
        eligible = select_eligible(manifest)
    records = plan_records(manifest, clips_root, out_root, records=eligible)
    if limit:
        records = records[:limit]

    factory = tracker_factory or default_tracker_factory
    results, trackers = [], []
    for r in records:
        clip = Path(r["clip"])
        dest = assert_staging_output(Path(r["dest"]))
        if not execute:
            results.append({"id": r["id"], "directory": r["directory"],
                            "clip": str(clip), "dest": str(dest),
                            "outcome": "pending",
                            "detail": "dry run: no model loaded, no video "
                                      "opened, no file written",
                            "array_written": False})
            continue
        if not clip.is_file():
            results.append({"id": r["id"], "directory": r["directory"],
                            "outcome": "missing_clip", "array_written": False,
                            "detail": f"clip not present at {clip}"})
            continue
        rec = extract_one(clip, dest, seq_len,
                          lambda: CountingTracker(factory()))
        rec["id"] = r["id"]
        rec["directory"] = r["directory"]
        trackers.append(rec.get("tracker_id"))
        results.append(rec)

    summary = {
        "executed": execute,
        "sequence_length": seq_len,
        "records": len(records),
        "outcomes": dict(sorted(Counter(r["outcome"] for r in results).items())),
        "arrays_written": sum(1 for r in results if r.get("array_written")),
        "tracker_instances": len(set(trackers)),
        "tracker_reuse": "none - a fresh HandTracker is constructed per clip",
        "clip_isolation": ("each clip constructs its own HandTracker and closes "
                           "it in a finally block, so MediaPipe VIDEO-mode "
                           "tracking state and the _ts_ms counter cannot cross "
                           "a clip boundary"),
        "timestamps_reset_per_clip": (
            all(r.get("tracker_fresh") is True for r in results
                if r["outcome"] in ("extracted", "skipped_existing", "rejected"))
            if execute else None),
        "production_logic_reused": (
            "ml_pipeline.preprocessing.prepare_dataset._sample_landmarks, "
            "imported unmodified"),
        "production_files_modified": 0,
        "resampling_note": RESAMPLING_NOTE,
        "output_format": "(T, 21, 3) float32 raw landmarks",
        "fabricated_frames": 0,
        "staging_output_root": rel(out_root),
        "dataset_files_written": 0,
        "model_files_written": 0,
        "per_clip": results,
    }
    if execute:
        built = [r for r in results if r.get("tracker_fresh") is not None]
        seqs = [r.get("tracker_seq") for r in built
                if r.get("tracker_seq") is not None]
        summary["trackers_constructed"] = len(seqs)
        summary["distinct_tracker_sequences"] = len(set(seqs))
        summary["all_trackers_distinct"] = bool(seqs) and len(set(seqs)) == len(seqs)
        summary["all_trackers_started_at_zero"] = bool(built) and all(
            r.get("tracker_fresh") is True for r in built)
        summary["timestamp_advanced_one_step_per_frame"] = all(
            r.get("ts_ms_after") == r.get("frames_seen") * 33
            for r in built if r.get("frames_seen") is not None)
        summary["tracker_distinctness_note"] = (
            "Measured with a monotonic construction counter, not id(): CPython "
            "reuses addresses, so a correct one-tracker-per-clip run reports "
            "repeated ids and a false negative.")
        summary["all_trackers_closed"] = all(
            r.get("tracker_closed") is True for r in built)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_execute_arguments(ap, "run landmark extraction")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    execute, _ = resolve_execute(sys.argv[1:])

    print("EXPERIMENT 5  Batch 1 tracker-isolated extraction adapter", flush=True)
    print(f"  manifest : {rel(ADAPTER_MANIFEST)}", flush=True)
    print(f"  clips    : {rel(BATCH_DIR / 'staging' / 'clips')}", flush=True)
    print(f"  output   : {rel(OUT_LANDMARKS)}", flush=True)
    print(f"\n  MODE: {'EXECUTE' if execute else 'DRY RUN'}"
          f"{'' if execute else ' - no model loaded, no video opened, nothing written'}",
          flush=True)

    summary = run(execute=execute, limit=args.limit)

    print(f"\n  records            {summary['records']}")
    print(f"  outcomes           {summary['outcomes']}")
    print(f"  arrays written     {summary['arrays_written']}")
    print(f"  distinct trackers  {summary['tracker_instances']}")
    print(f"  dataset writes     {summary['dataset_files_written']}")
    print(f"  fabricated frames  {summary['fabricated_frames']}")
    if execute:
        print(f"  all trackers distinct {summary['all_trackers_distinct']}")
        print(f"  all trackers closed   {summary['all_trackers_closed']}")
        AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        LOG_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {rel(LOG_JSON)}")
    else:
        for r in summary["per_clip"][:5]:
            print(f"  [{r['outcome']:<8}] {r['id']}  ->  {r['dest']}")
        print(f"  ... {summary['records']} records total")
        print("\nDRY RUN COMPLETE - no model loaded, no video opened, nothing written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())