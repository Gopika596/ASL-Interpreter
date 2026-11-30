#!/usr/bin/env python
"""Task 2 runner: bounded, resumable acquisition across the 100-class vocabulary.

Design points required by the task:

* Bounded batches, per-attempt timeouts, bounded retries, and a progress file
  flushed after every attempt so a killed run can be resumed.
* A persistent dead-URL ledger so a URL that already failed is never retried.
  Source-level deaths (lillybauer) are skipped before any network call.
* Duplicate prevention: a clip is rejected if its sequence is byte-identical to
  anything already stored, and every accepted sequence records the sha1 of both
  its raw clip and its sequence.
* Isolation: raw clips and sequences go only to the day5 trees.
* Every accepted clip is rendered to a contact sheet for visual label checking;
  nothing is accepted into a training-eligible set until that check passes.

Never reads the test split and never writes an official manifest.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ml_pipeline.training.day5.acquisition_core import (
    Candidate, evaluate_clip, normalise_run, probe_video, section_string,
    sha1_bytes, verify_sequence, cut_frames, candidate_to_dict,
    detected_indices as core_detected_indices,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CAND_INDEX = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
              / "candidate_index.json")
PRIORITY_JSON = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
                 / "priority_day5.json")
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
FRAMES_DIR = PROJECT_ROOT / "_day5_frames"
DEAD_LEDGER = OUT_DIR / "dead_urls.json"
PROGRESS = OUT_DIR / "acquisition_progress.json"
SUMMARY = OUT_DIR / "acquisition_summary.json"

LOCAL_POOLS = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot",
    RAW_DIR,
]
EXISTING_NPY_DIRS = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4",
    NPY_DIR,
]
DEAD_SOURCES = ("lillybauer",)

DOWNLOAD_TIMEOUT = 240
CUT_TIMEOUT = 600
MAX_RETRIES = 1


# ------------------------------------------------------------- utilities -- #
def log(msg: str) -> None:
    print(msg, flush=True)


def load_json(p: Path, default):
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            log(f"  WARN: {p.name} unreadable, starting fresh")
    return default


def rel_label(path: Path) -> str:
    """Project-relative path when possible.

    `relative_to` raises ValueError for anything outside the repo, and the
    callers swallow exceptions -- which silently produced an EMPTY duplicate
    index (i.e. no duplicate detection at all) instead of an error.
    """
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def existing_hashes() -> dict[str, str]:
    """sha1 of the *array contents* of every .npy already stored.

    Hashing the file bytes would include the .npy header, so a file written by
    this module could never collide with an existing one. Both sides must hash
    the decoded array for the duplicate check to work at all.
    """
    h: dict[str, str] = {}
    for base in EXISTING_NPY_DIRS:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                h.setdefault(sha1_bytes(np.load(f).tobytes()), rel_label(f))
            except (OSError, ValueError) as e:
                log(f"  WARN: could not index {f.name}: {type(e).__name__}")
    return h


def index_local_videos() -> tuple[dict, dict]:
    """Map video_id -> local path, and content hash -> paths.

    Byte-identical aliases matter: several local files are the same whole video
    saved under different gloss names, so a clip annotated against one gloss
    can be cut from the other copy without guessing.
    """
    by_id: dict[str, Path] = {}
    by_hash: dict[str, list[Path]] = defaultdict(list)
    by_name: dict[str, Path] = {}
    for pool in LOCAL_POOLS:
        if not pool.is_dir():
            continue
        for f in sorted(pool.glob("*.mp4")):
            by_name[f.name] = f
            try:
                digest = sha1_bytes(f.read_bytes())
            except OSError:
                continue
            by_hash[digest].append(f)
            if f.stem.startswith("acq_"):
                vid = f.stem[4:]
                if len(vid) == 11 and "_" not in vid:
                    by_id.setdefault(vid, f)
    return {"by_id": {k: str(v) for k, v in by_id.items()},
            "by_hash": {k: [str(x) for x in v] for k, v in by_hash.items()},
            "by_name": {k: str(v) for k, v in by_name.items()}}, by_hash


def sequence_fingerprint(arr: np.ndarray) -> str:
    """Coarse perceptual fingerprint of a sequence.

    Two recordings of the same sign instance differ in sensor noise but share
    the shape of their landmark motion-energy profile, so an exact hash cannot
    detect a re-acquisition of a clip that is already in the dataset.

    The profile is resampled to a fixed length, max-normalised, then rounded to
    one decimal, so ~1% per-landmark noise cannot change the descriptor while a
    different sign's profile still will.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape[0] > 1:
        per_frame = np.linalg.norm(np.diff(arr, axis=0), axis=-1)  # (T-1, ...) or (T-1,)
        prof = per_frame.reshape(per_frame.shape[0], -1).mean(axis=1)
    else:
        prof = np.zeros(1)
    pts = np.linspace(0, len(prof) - 1, 10)
    resampled = np.interp(pts, np.arange(len(prof)), prof)
    resampled = resampled / max(float(resampled.max()), 1e-9)
    return ",".join(f"{x:.1f}" for x in resampled)


def existing_fingerprints() -> dict[str, str]:
    out: dict[str, str] = {}
    for base in EXISTING_NPY_DIRS:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                out.setdefault(sequence_fingerprint(np.load(f)), rel_label(f))
            except (OSError, ValueError) as e:
                log(f"  WARN: could not fingerprint {f.name}: {type(e).__name__}")
    return out


def find_local_video(cand: Candidate, idx: dict) -> Path | None:
    """Best local whole video for this candidate, or None.

    Preference order: exact YouTube id > gloss/source/signer filename > a
    byte-identical alias of either. Never a file whose name points at a
    different gloss, source or signer, so a video can never be relabelled.
    """
    tried: list[Path] = []
    p = idx["by_id"].get(cand.video_id)
    if p:
        tried.append(Path(p))
    if cand.signer_id is not None:
        n = f"acq_{cand.gloss.lower()}_{cand.source}_signer{cand.signer_id}.mp4"
        p = idx["by_name"].get(n)
        if p:
            tried.append(Path(p))
    seen = set()
    for t in tried:
        if str(t) in seen:
            continue
        seen.add(str(t))
        info = probe_video(t)
        if not info:
            continue
        if cand.frame_start >= 0 and cand.frame_end < info["frames"]:
            return t
    return None


# ------------------------------------------------------------ acquisition -- #
def acquire_raw(cand: Candidate, idx: dict, dead: set) -> tuple[str, Path | None]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{cand.gloss}_{cand.source}_{cand.video_id}_{cand.frame_start}-{cand.frame_end}"
    out = RAW_DIR / f"{stem}.mp4"
    if out.is_file() and out.stat().st_size > 1024:
        return f"CACHED({out.stat().st_size}B)", out

    local = find_local_video(cand, idx)
    if local is not None:
        ok, msg = cut_frames(local, cand.frame_start, cand.frame_end, out)
        if ok:
            return f"LOCAL-CUT({msg} from {local.name})", out

    if cand.url in dead:
        return "SKIPPED(known dead URL)", None

    ffmpeg_dir = str((PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build"
                      / "bin").resolve())
    cmd_probe = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", ffmpeg_dir,
                 "-J", "--no-warnings", cand.url]
    try:
        pr = subprocess.run(cmd_probe, capture_output=True, text=True, timeout=180)
        info = json.loads(pr.stdout)
        for f in info.get("formats", []):
            if f.get("vcodec") not in (None, "none") and f.get("fps"):
                fps = float(f["fps"])
                break
    except Exception:  # noqa: BLE001
        return "FAILED(metadata probe)", None
    if not fps:
        return "FAILED(no video stream)", None

    section = section_string(cand, fps)
    cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", ffmpeg_dir,
           cand.url, "--download-sections", section,
           "--format", "bv*[height<=480]+ba/b[height<=480]",
           "--merge-output-format", "mp4", "--no-playlist", "--no-part",
           "--no-warnings", "--socket-timeout", "60", "--retries", "1",
           "--fragment-retries", "1", "--quiet", "--output", str(out)]
    last = ""
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=DOWNLOAD_TIMEOUT)
        except subprocess.TimeoutExpired:
            last = "TIMEOUT"
            continue
        if out.is_file() and out.stat().st_size > 1024:
            return (f"REMOTE-SECTION({out.stat().st_size}B, {section} @ {fps}fps, "
                    f"attempt {attempt})"), out
        err = (pr.stderr or pr.stdout or "").strip().splitlines()
        last = err[-1][:100] if err else f"rc={pr.returncode}"
        if out.is_file():
            out.unlink()
        time.sleep(1.5)
    return f"FAILED({last})", None


def decode_and_gate(cand: Candidate, video: Path) -> tuple[dict, np.ndarray | None]:
    import cv2
    from app.ml.landmarks import HandTracker

    cap = cv2.VideoCapture(str(video))
    frames: list[np.ndarray] = []
    flags: list[bool] = []
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lm, _ = tracker.process(frame)
            hit = lm is not None and lm.shape == (21, 3)
            flags.append(hit)
            if hit:
                frames.append(lm.astype(np.float32))
    finally:
        cap.release()
        tracker.close()

    rep = evaluate_clip(frames, flags, frames_decoded=len(flags),
                        normalizer=normalise_run)
    if not rep.accepted:
        return {"quality": asdict(rep), "accepted": False,
                "reason": f"quality gate: {rep.reason}"}, None

    span = core_detected_indices(flags, rep.run_frames[0], rep.run_length)
    lo, hi = span
    seq = normalise_run(frames[lo:hi])
    bad = verify_sequence(seq)
    if bad:
        return {"quality": asdict(rep), "accepted": False,
                "reason": f"sequence invalid: {bad}"}, None
    return {"quality": asdict(rep), "accepted": True, "reason": "passed all gates"}, seq


def contact_sheet(video: Path, out_png: Path, n: int = 4) -> bool:
    ffmpeg = (PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build"
              / "bin" / "ffmpeg.exe")
    if not ffmpeg.is_file():
        return False
    info = probe_video(video)
    total = info.get("frames", 0)
    if total < 1:
        return False
    picks = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
    sel = "+".join(f"eq(n\\,{p})" for p in picks)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-vf", f"select='{sel}',scale=300:-1,tile={n}x1", "-frames:v", "1",
           str(out_png)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False
    return out_png.is_file() and out_png.stat().st_size > 1000


def candidate_fields() -> set[str]:
    return set(Candidate.__dataclass_fields__)


def to_candidate(d: dict) -> Candidate:
    """Rebuild a Candidate, ignoring the derived `span` key written to JSON."""
    return Candidate(**{k: v for k, v in d.items() if k in candidate_fields()})


# ------------------------------------------------------------------ main --- #
def main():
    ap = argparse.ArgumentParser(description="Day 5 bounded acquisition")
    ap.add_argument("--max-attempts", type=int, default=0)
    ap.add_argument("--bands", nargs="*", type=int, default=None,
                    help="priority bands to attempt (default: 1 2 3 4)")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    NPY_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    pri = load_json(PRIORITY_JSON, {})
    cands_raw = load_json(CAND_INDEX, [])
    if not cands_raw:
        log("candidate index empty - run build_priority.py first")
        return 1
    cands = {to_candidate(c).key: c for c in cands_raw}

    bands = set(args.bands or [1, 2, 3, 4])
    band_of = {r["gloss"]: r["priority_band"] for r in pri.get("rows", [])}
    todo = []
    for c in cands.values():
        if c["source"] in DEAD_SOURCES:
            continue
        if args.sources and c["source"] not in args.sources:
            continue
        if band_of.get(c["gloss"], 5) not in bands:
            continue
        todo.append(c)
    # scarcer classes first, then deterministic ordering
    todo.sort(key=lambda c: (band_of.get(c["gloss"], 5), c["gloss"], c["frame_start"]))
    if args.max_attempts:
        todo = todo[: args.max_attempts]

    results = [] if args.restart else load_json(PROGRESS, [])
    done = {(r["gloss"], r["video_id"], r["frame_start"]) for r in results}
    todo = [c for c in todo if (c["gloss"], c["video_id"], c["frame_start"]) not in done]
    dead = set() if args.restart else set(load_json(DEAD_LEDGER, []))

    if args.restart and PROGRESS.is_file():
        PROGRESS.unlink()
    log(f"candidates in scope: {len(todo)} (resuming with {len(results)} done, "
        f"{len(dead)} dead URLs)")
    if args.dry_run:
        for c in todo:
            log(f"  {c['gloss']:<12} {c['source']:<11} {c['video_id']} "
                f"{c['frame_start']}-{c['frame_end']}")
        return 0

    idx, _ = index_local_videos()
    hashes = existing_hashes()
    fingerprints = existing_fingerprints()
    log(f"local videos indexed: {len(idx['by_id'])} by id, "
        f"{len(idx['by_hash'])} by content hash")

    t_start = time.time()
    for i, c in enumerate(todo, 1):
        cand = to_candidate(c)
        rec = candidate_to_dict(cand)
        rec["band"] = band_of.get(cand.gloss, 5)
        log(f"[{i}/{len(todo)}] {cand.gloss:<12} {cand.source:<11} "
            f"{cand.video_id} {cand.frame_start}-{cand.frame_end}")

        dl, video = acquire_raw(cand, idx, dead)
        rec["download"] = dl
        if video is None:
            rec["verdict"] = "DOWNLOAD_FAILED"
            rec["label_status"] = "n/a"
            if dl.startswith(("FAILED", "TIMEOUT")):
                dead.add(cand.url)
                DEAD_LEDGER.write_text(json.dumps(sorted(dead), indent=2),
                                       encoding="utf-8")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        try:
            gate, seq = decode_and_gate(cand, video)
        except Exception as e:  # noqa: BLE001
            gate, seq = {"accepted": False, "reason": f"{type(e).__name__}: {e}"[:140]}, None
        rec.update(gate)
        if seq is None:
            rec["label_status"] = "not-reviewed"
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        seq_hash = sha1_bytes(seq.tobytes())
        if seq_hash in hashes:
            rec["accepted"] = False
            rec["verdict"] = "REJECTED: byte-identical to existing sequence"
            rec["duplicate_of"] = hashes[seq_hash]
            rec["label_status"] = "n/a"
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        fp = sequence_fingerprint(seq)
        if fp in fingerprints:
            rec["accepted"] = False
            rec["verdict"] = "REJECTED: near-identical to existing sequence"
            rec["near_duplicate_of"] = fingerprints[fp]
            rec["label_status"] = "n/a"
            log(f"   -> near-duplicate of {fingerprints[fp].split('/')[-1]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        name = f"{cand.gloss}_{cand.source}_{cand.video_id}_{cand.frame_start}.npy"
        path = NPY_DIR / name
        np.save(path, seq)
        hashes[seq_hash] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        fingerprints[fp] = hashes[seq_hash]
        rec.update({
            "accepted": True,
            "verdict": "AWAITING_VISUAL_LABEL_CHECK",
            "sequence": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha1": seq_hash,
            "shape": list(seq.shape),
            "dtype": str(seq.dtype),
            "clip_sha1": sha1_bytes(video.read_bytes()),
            "label_status": "pending",
        })
        sheet = FRAMES_DIR / f"{cand.gloss}_{cand.source}_{cand.video_id}_{cand.frame_start}.png"
        rec["contact_sheet"] = (str(sheet.relative_to(PROJECT_ROOT)).replace("\\", "/")
                                if contact_sheet(video, sheet) else None)
        log(f"   -> accepted, sheet={'yes' if rec['contact_sheet'] else 'no'}")
        results.append(rec)
        PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    accepted = [r for r in results if r.get("accepted")]
    summary = {
        "attempted": len(results),
        "clips_obtained": sum(1 for r in results
                              if r["download"].startswith(("LOCAL-CUT", "REMOTE-SECTION", "CACHED"))),
        "local_cut": sum(1 for r in results if r["download"].startswith("LOCAL-CUT")),
        "remote_section": sum(1 for r in results if r["download"].startswith("REMOTE-SECTION")),
        "download_failed": sum(1 for r in results if r.get("verdict") == "DOWNLOAD_FAILED"),
        "gate_rejected": sum(1 for r in results
                             if not r.get("accepted") and r.get("verdict") is None),
        "duplicates_rejected": sum(1 for r in results
                                   if "identical" in str(r.get("verdict", ""))),
        "accepted_pending_label_check": len(accepted),
        "dead_urls_recorded": len(dead),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "by_source_attempted": {},
        "by_source_accepted": {},
    }
    for r in results:
        s = r["source"]
        summary["by_source_attempted"][s] = summary["by_source_attempted"].get(s, 0) + 1
        if r.get("accepted"):
            summary["by_source_accepted"][s] = summary["by_source_accepted"].get(s, 0) + 1
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    raise SystemExit(main())
