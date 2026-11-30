#!/usr/bin/env python
"""Acquire the five zero-data classes with the Day 6 corrected pipeline.

Reuses the validated Day 6 machinery unchanged (mode selection from URL type
and window type, HTML-body rejection, contiguous hand-run trimming, normalised
motion-energy floor, exact + perceptual duplicate rejection against every
sequence already in the repo, sequence validation, contact sheet per clip) and
only narrows the input to the five target classes.

Writes to the isolated five_classes trees; official MS-ASL splits and all
existing models are untouched.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from ml_pipeline.training.day5.acquisition_core import (  # noqa: E402
    detected_indices, evaluate_clip, normalise_run, verify_sequence,
)
from ml_pipeline.training.day5.acquire import (  # noqa: E402
    sequence_fingerprint, rel_label, find_local_video,
)
import ml_pipeline.training.day6.acquire as d6  # noqa: E402

CANDS = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "five_classes"
         / "candidates_five.json")
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "five_classes"
NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "five_classes"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "five_classes"
SHEETS = PROJECT_ROOT / "_five_frames" / "new"
PROGRESS = OUT_DIR / "acquisition_progress.json"
SUMMARY = OUT_DIR / "acquisition_summary.json"
DEAD = OUT_DIR / "dead_urls.json"

# dedup must consider every tree that already holds sequences
EXISTING = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6",
    NPY_DIR,
]
POOLS = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day6",
    RAW_DIR,
]

d6.RAW_DIR = RAW_DIR
d6.NPY_DIR = NPY_DIR
d6.OUT_DIR = OUT_DIR
d6.PROJECT_ROOT_SHEETS = SHEETS


def log(m):
    print(m, flush=True)


def index_videos():
    by_id, by_hash, by_name = {}, defaultdict(list), {}
    for pool in POOLS:
        if not pool.is_dir():
            continue
        for f in sorted(pool.glob("*.mp4")):
            by_name[f.name] = str(f)
            try:
                by_hash[d6.sha1_bytes(f.read_bytes())].append(str(f))
            except OSError:
                continue
            if f.stem.startswith("acq_"):
                vid = f.stem[4:]
                if len(vid) == 11 and "_" not in vid:
                    by_id.setdefault(vid, str(f))
    return {"by_id": by_id,
            "by_hash": {k: [str(x) for x in v] for k, v in by_hash.items()},
            "by_name": by_name}


def hashes_and_prints():
    h, p = {}, {}
    for base in EXISTING:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                arr = np.load(f)
            except (OSError, ValueError):
                continue
            h.setdefault(d6.sha1_bytes(arr.tobytes()), rel_label(f))
            p.setdefault(sequence_fingerprint(arr), rel_label(f))
    return h, p


def main():
    for d in (OUT_DIR, RAW_DIR, NPY_DIR, SHEETS):
        d.mkdir(parents=True, exist_ok=True)
    cands = json.loads(CANDS.read_text(encoding="utf-8"))
    results = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.is_file() else []
    done = {(r["gloss"], r["video_id"], r["frame_start"]) for r in results}
    todo = [c for c in cands
            if (c["gloss_upper"], c["video_id"], c["frame_start"]) not in done]
    dead = set(json.loads(DEAD.read_text(encoding="utf-8")) if DEAD.is_file() else [])

    idx = index_videos()
    H, P = hashes_and_prints()
    log(f"candidates={len(cands)} remaining={len(todo)} already={len(results)}")
    log(f"dedup index: {len(H)} exact / {len(P)} fingerprint over {len(EXISTING)} trees")

    src_fail = defaultdict(int)
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        g = c["gloss_upper"]
        rec = {k: c.get(k) for k in ("gloss_upper", "url", "video_id", "source",
                                     "signer_id", "frame_start", "frame_end",
                                     "whole_video", "fps", "split_wlasl",
                                     "canonical_url", "instance_id", "bbox")}
        rec["gloss"] = g
        log(f"[{i}/{len(todo)}] {g:<8}{c['source']:<16}{c['video_id']:<8}"
            f"{'WHOLE' if c['whole_video'] else 'FRAME'}")

        try:
            dl, video = d6.acquire_raw(c, idx, dead)
        except Exception as e:  # noqa: BLE001
            dl, video = f"FAILED({type(e).__name__}: {str(e)[:60]})", None
        rec["download"] = dl
        if video is None:
            rec["verdict"] = "DOWNLOAD_FAILED"
            rec["label_status"] = "n/a"
            src_fail[c["source"]] += 1
            if dl.startswith(("FAILED", "TIMEOUT")):
                dead.add(c["url"])
                DEAD.write_text(json.dumps(sorted(dead), indent=2), encoding="utf-8")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        src_fail[c["source"]] = 0

        cap_frames, flags = [], []
        import cv2
        from app.ml.landmarks import HandTracker
        cap = cv2.VideoCapture(str(video))
        tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
        try:
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                lm, _ = tracker.process(f)
                hit = lm is not None and lm.shape == (21, 3)
                flags.append(hit)
                if hit:
                    cap_frames.append(lm.astype(np.float32))
        finally:
            cap.release()
            tracker.close()

        from dataclasses import asdict
        rep = evaluate_clip(cap_frames, flags, frames_decoded=len(flags),
                            normalizer=normalise_run)
        rec["quality"] = asdict(rep)
        if not rep.accepted:
            rec.update({"accepted": False, "verdict": f"REJECTED: {rep.reason}",
                        "label_status": "not-reviewed"})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        lo, hi = detected_indices(flags, rep.run_frames[0], rep.run_length)
        seq = normalise_run(cap_frames[lo:hi])
        bad = verify_sequence(seq)
        if bad:
            rec.update({"accepted": False, "verdict": f"REJECTED: {bad}",
                        "label_status": "not-reviewed"})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        hh = d6.sha1_bytes(seq.tobytes())
        if hh in H:
            rec.update({"accepted": False, "label_status": "n/a",
                        "verdict": "REJECTED: byte-identical to existing sequence",
                        "duplicate_of": H[hh]})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        fpv = sequence_fingerprint(seq)
        if fpv in P:
            rec.update({"accepted": False, "label_status": "n/a",
                        "verdict": "REJECTED: near-identical to existing sequence",
                        "near_duplicate_of": P[fpv]})
            log(f"   -> near-dup of {P[fpv].split('/')[-1]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        name = f"{g}_{c['source']}_{c['video_id']}_{c['frame_start']}.npy"
        path = NPY_DIR / name
        np.save(path, seq)
        H[hh] = rel_label(path)
        P[fpv] = H[hh]
        sheet = SHEETS / f"{name[:-4]}.png"
        rec.update({
            "accepted": True,
            "verdict": ("AWAITING_LABEL_REVIEW (whole-video: sign identity is "
                        "structural)" if c["whole_video"] else
                        "AWAITING_LABEL_REVIEW (frame-ranged: boundary risk)"),
            "sequence": rel_label(path), "sha1": hh,
            "shape": list(seq.shape), "dtype": str(seq.dtype),
            "clip_sha1": d6.sha1_bytes(video.read_bytes()),
            "label_status": "pending",
            "contact_sheet": rel_label(sheet) if d6.contact_sheet(video, sheet) else None,
        })
        log("   -> accepted")
        results.append(rec)
        PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    acc = [r for r in results if r.get("accepted")]
    summ = {
        "attempted": len(results),
        "by_gloss": {g: {"attempted": sum(1 for r in results if r["gloss"] == g),
                         "accepted": sum(1 for r in acc if r["gloss"] == g)}
                     for g in sorted({r["gloss"] for r in results})},
        "retrieved": sum(1 for r in results if r["download"].startswith(
            ("DIRECT", "LOCAL-CUT", "YT-SECTION", "YT-WHOLE", "CACHED"))),
        "by_mode": dict(Counter(r["download"].split("(")[0] for r in results)),
        "download_failed": sum(1 for r in results
                               if r.get("verdict") == "DOWNLOAD_FAILED"),
        "gate_rejected": sum(1 for r in results if not r.get("accepted")
                             and r.get("quality")),
        "duplicates": sum(1 for r in results
                          if "identical" in str(r.get("verdict", ""))),
        "accepted_pending_review": len(acc),
        "by_source_accepted": dict(Counter(r["source"] for r in acc)),
        "dead_urls": len(dead),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    SUMMARY.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    log(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
