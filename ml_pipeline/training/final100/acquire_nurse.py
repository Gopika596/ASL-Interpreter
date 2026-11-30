#!/usr/bin/env python
"""Part 1: acquire NURSE training sequences from the official MS-ASL corpus.

This is the outcome the five-class milestone did not reach: NURSE has no
verifiable WLASL source, but 24 NURSE **train** records in the official MS-ASL
manifest are still live on YouTube. MS-ASL annotations are time windows in
seconds, not frame indices, so the Day 6 frame->second conversion does not apply
here; the section request is issued directly from the manifest window.

Only split == "train" records are touched. The alive val and test records are
deliberately left untouched so the official evaluation splits stay intact.

Everything runs through the validated Day 5/6 core: contiguous hand-present run
trimming, normalised motion-energy floor, sequence validation, exact and
perceptual duplicate rejection against every sequence already in the repo.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from ml_pipeline.training.day5.acquisition_core import (  # noqa: E402
    detected_indices, evaluate_clip, normalise_run, verify_sequence)
from ml_pipeline.training.day5.acquire import (  # noqa: E402
    sequence_fingerprint, rel_label)

PROBE = ROOT / "ml_pipeline" / "models" / "final100" / "nurse_msasl_probe.json"
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "final100"
NPY = ROOT / "ml_pipeline" / "datasets" / "processed" / "final100"
OUT = ROOT / "ml_pipeline" / "models" / "final100"
PROGRESS = OUT / "nurse_acquisition_progress.json"
SUMMARY = OUT / "nurse_acquisition_summary.json"
FFMPEG_DIR = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
SHEETS = ROOT / "_final100_frames"

EXISTING_NPY = [
    ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100",
    ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot",
    ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4",
    ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5",
    ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6",
    ROOT / "ml_pipeline" / "datasets" / "processed" / "five_classes",
    NPY,
]


def log(m):
    print(m, flush=True)


def fetch_section(url, start, end, out: Path, timeout=420):
    """Download exactly the annotated time window. start/end are SECONDS."""
    if out.is_file() and out.stat().st_size > 1024:
        return f"CACHED({out.stat().st_size}B)", True
    section = f"*{start:.3f}-{end:.3f}"
    cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", str(FFMPEG_DIR),
           url, "--download-sections", section,
           "--format", "bv*[height<=480]+ba/b[height<=480]",
           "--merge-output-format", "mp4", "--no-playlist", "--no-part",
           "--no-warnings", "--socket-timeout", "60", "--retries", "2",
           "--fragment-retries", "2", "--quiet", "--output", str(out)]
    last = ""
    for attempt in (1, 2):
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            last = "TIMEOUT"
            continue
        if out.is_file() and out.stat().st_size > 1024:
            if out.read_bytes()[:15].lstrip()[:1] == b"<":
                out.unlink()
                last = "HTML body, not media"
                continue
            return f"SECTION({out.stat().st_size}B, {section}, try {attempt})", True
        if out.is_file():
            out.unlink()
        last = "empty"
    return f"FAILED({last})", False


def gate_and_extract(video: Path):
    import cv2
    from app.ml.landmarks import HandTracker
    cap = cv2.VideoCapture(str(video))
    frames, flags = [], []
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
                frames.append(lm.astype(np.float32))
    finally:
        cap.release()
        tracker.close()
    rep = evaluate_clip(frames, flags, frames_decoded=len(flags),
                        normalizer=normalise_run)
    if not rep.accepted:
        return asdict(rep), None
    lo, hi = detected_indices(flags, rep.run_frames[0], rep.run_length)
    seq = normalise_run(frames[lo:hi])
    bad = verify_sequence(seq)
    if bad:
        return asdict(rep), None
    return asdict(rep), seq


def contact_sheet(video: Path, out_png: Path, n=3):
    ffmpeg = FFMPEG_DIR / "ffmpeg.exe"
    import cv2
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if total < 1:
        return False
    picks = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
    sel = "+".join(f"eq(n\\,{p})" for p in picks)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
           "-vf", f"select={sel},scale=300:-1,setsar=1,tile={n}x1",
           "-frames:v", "1", str(out_png)]
    subprocess.run(cmd, capture_output=True, timeout=300)
    return out_png.is_file() and out_png.stat().st_size > 1000


def main():
    for d in (OUT, RAW, NPY, SHEETS):
        d.mkdir(parents=True, exist_ok=True)
    probe = json.loads(PROBE.read_text(encoding="utf-8"))

    todo = []
    for vid in probe["alive_videos"]:
        for r in probe["records_per_video"][vid]:
            if r["split"] == "train":
                todo.append(r)
    todo.sort(key=lambda r: r["id"])
    log(f"alive TRAIN-split NURSE records to acquire: {len(todo)}")

    H, P = {}, {}
    for base in EXISTING_NPY:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                a = np.load(f)
            except (OSError, ValueError):
                continue
            H.setdefault(hashlib.sha1(a.tobytes()).hexdigest(), rel_label(f))
            P.setdefault(sequence_fingerprint(a), rel_label(f))
    log(f"dedup index: {len(H)} exact / {len(P)} fingerprint")

    results = json.loads(PROGRESS.read_text(encoding="utf-8")) \
        if PROGRESS.is_file() else []
    done = {r["record_id"] for r in results}
    todo = [r for r in todo if r["id"] not in done]

    t0 = time.time()
    for i, r in enumerate(todo, 1):
        rec = dict(r)
        rec["record_id"] = r["id"]
        out = RAW / f"{r['id']}.mp4"
        dl, ok = fetch_section(r["url"], float(r["start_time"]),
                               float(r["end_time"]), out)
        rec["download"] = dl
        log(f"[{i}/{len(todo)}] {r['id']}  {r['url'].rsplit('=',1)[-1]}  "
            f"{r['start_time']}-{r['end_time']}s")
        if not ok:
            rec.update({"accepted": False, "verdict": "DOWNLOAD_FAILED",
                        "label_status": "n/a"})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        try:
            q, seq = gate_and_extract(out)
        except Exception as e:  # noqa: BLE001
            rec.update({"accepted": False, "verdict": f"ERROR {type(e).__name__}",
                        "label_status": "not-reviewed"})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        rec["quality"] = q
        if seq is None:
            rec.update({"accepted": False, "verdict": f"REJECTED: {q['reason']}",
                        "label_status": "not-reviewed"})
            log(f"   rejected: {q['reason'][:60]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        h = hashlib.sha1(seq.tobytes()).hexdigest()
        if h in H:
            rec.update({"accepted": False, "label_status": "n/a",
                        "verdict": "REJECTED: byte-identical to existing sequence",
                        "duplicate_of": H[h]})
            log(f"   duplicate of {H[h].split('/')[-1]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        fp = sequence_fingerprint(seq)
        if fp in P:
            rec.update({"accepted": False, "label_status": "n/a",
                        "verdict": "REJECTED: near-identical to existing sequence",
                        "near_duplicate_of": P[fp]})
            log(f"   near-duplicate of {P[fp].split('/')[-1]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        path = NPY / f"{r['id']}.npy"
        np.save(path, seq)
        H[h] = rel_label(path)
        P[fp] = H[h]
        sheet = SHEETS / f"{r['id']}.png"
        rec.update({
            "accepted": True, "verdict": "AWAITING_VISUAL_LABEL_CHECK",
            "sequence": rel_label(path), "sha1": h,
            "shape": list(seq.shape), "dtype": str(seq.dtype),
            "label_status": "pending",
            "contact_sheet": rel_label(sheet) if contact_sheet(out, sheet) else None,
        })
        log("   accepted, awaiting visual check")
        results.append(rec)
        PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    acc = [r for r in results if r.get("accepted")]
    summ = {
        "attempted": len(results),
        "retrieved": sum(1 for r in results if r["download"].startswith(
            ("SECTION", "CACHED"))),
        "download_failed": sum(1 for r in results
                               if r.get("verdict") == "DOWNLOAD_FAILED"),
        "gate_rejected": sum(1 for r in results if r.get("quality")
                             and not r.get("accepted")),
        "duplicates": sum(1 for r in results if "identical" in str(r.get("verdict", ""))),
        "accepted_pending_visual_check": len(acc),
        "split": "train only; no val or test record was touched",
        "corpus": "official MS-ASL (manifest windows, seconds)",
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    SUMMARY.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    log(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()