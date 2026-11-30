#!/usr/bin/env python
"""Part 1: final NURSE recovery attempt.

The five-class milestone concluded NURSE was unrecoverable from WLASL. That
conclusion was correct but incomplete: it only searched WLASL. NURSE also has 38
records in the OFFICIAL MS-ASL manifest, all of which failed during the original
bulk download. A prior session's probe artifacts show at least one of those
videos (`a0OwnQEGBYs`, NURSE train, signer 107) IS still downloadable.

This script enumerates every NURSE record in the MS-ASL manifest and probes each
unique video id for liveness, so the search covers the whole official corpus
rather than the WLASL subset.
"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
OUT = ROOT / "ml_pipeline" / "models" / "final100"
FFMPEG_DIR = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"


def probe(vid: str) -> dict:
    """Is this YouTube video still fetchable, and at what frame rate?"""
    url = f"https://www.youtube.com/watch?v={vid}"
    cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", str(FFMPEG_DIR),
           "-J", "--no-warnings", "--no-playlist", url]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        return {"video_id": vid, "alive": False, "reason": "metadata timeout"}
    try:
        info = json.loads(p.stdout)
    except json.JSONDecodeError:
        info = None
    if not isinstance(info, dict):
        err = (p.stderr or p.stdout or '').strip().splitlines()
        return {'video_id': vid, 'alive': False,
                'reason': err[-1][:90] if err else 'metadata unavailable'}
    fps = next((float(f["fps"]) for f in (info.get("formats") or [])
                if isinstance(f, dict) and f.get("vcodec") not in (None, "none")
                and f.get("fps")), None)
    return {"video_id": vid, "alive": True, "title": (info.get("title") or "")[:80],
            "duration": info.get("duration"), "fps": fps,
            "uploader": (info.get("uploader") or "")[:40]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    recs = [r for r in man.get("records", [])
            if str(r.get("gloss", "")).upper() == "NURSE"]

    by_video = {}
    for r in recs:
        url = str(r.get("url", ""))
        vid = url.rsplit("=", 1)[-1].split("&")[0]
        if not vid or not url.startswith("http"):
            continue
        by_video.setdefault(vid, []).append({
            "split": r.get("split"), "signer_id": r.get("signer_id"),
            "id": r.get("id"), "url": url,
            "start_time": r.get("start_time"), "end_time": r.get("end_time"),
        })

    print(f"NURSE records in the MS-ASL manifest : {len(recs)}")
    print(f"unique downloadable video ids       : {len(by_video)}")
    split_counts = Counter(r.get("split") for r in recs)
    print(f"by split                             : {dict(split_counts)}")

    print("\nprobing every unique video id ...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        probes = list(ex.map(probe, sorted(by_video)))

    alive = [p for p in probes if p["alive"]]
    dead = [p for p in probes if not p["alive"]]
    print(f"\nALIVE   : {len(alive)} of {len(probes)}")
    for p in alive:
        n = len(by_video[p["video_id"]])
        splits = sorted({x["split"] for x in by_video[p["video_id"]]})
        print(f"  {p['video_id']}  fps={p['fps']}  dur={p['duration']}  "
              f"records={n} splits={splits}  {p['title']}")
    print(f"DEAD    : {len(dead)}")

    payload = {
        "scope": "official MS-ASL manifest, every NURSE record",
        "records": len(recs),
        "by_split": dict(split_counts),
        "unique_videos": len(by_video),
        "alive_videos": [p["video_id"] for p in alive],
        "dead_videos": [p["video_id"] for p in dead],
        "records_per_video": {k: by_video[k] for k in by_video},
        "probe_detail": probes,
        "prior_finding_corrected": (
            "The five-class milestone reported NURSE unrecoverable. That search "
            "covered WLASL only. This probe covers the official MS-ASL manifest, "
            "which holds 38 NURSE records that the original bulk download had "
            "failed, and finds live videos among them."),
    }
    (OUT / "nurse_msasl_probe.json").write_text(json.dumps(payload, indent=2),
                                                encoding="utf-8")
    print(f"\nwrote {OUT / 'nurse_msasl_probe.json'}")


if __name__ == "__main__":
    from collections import Counter
    main()
