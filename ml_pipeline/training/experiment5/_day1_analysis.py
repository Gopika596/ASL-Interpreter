#!/usr/bin/env python
"""Day 1 recovery batch analysis: select ~200 high-priority train records."""
from __future__ import annotations
import json, os
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Users\ASUS\Downloads\signlang")
QPATH = ROOT / "ml_pipeline/models/exp_100_recovery_ledger/recovery_queue.json"
B1PLAN = ROOT / "ml_pipeline/models/exp_100_recovery_ledger_batch1/batch1_plan.json"
DEAD = ROOT / "ml_pipeline/datasets/raw/msasl100/clips/dead_urls.json"
STAGE_CLIPS = ROOT / "ml_pipeline/models/exp_100_recovery_ledger_batch1/staging/clips"
STAGE_CACHE = ROOT / "ml_pipeline/models/exp_100_recovery_ledger_batch1/staging/_video_cache"

q = json.loads(QPATH.read_text())
dead = set(x for x in json.loads(DEAD.read_text()) if isinstance(x, str) and x.startswith("train_"))
b1_ids = {r["record_id"] for r in json.loads(B1PLAN.read_text())}

staged = set()
if STAGE_CLIPS.is_dir():
    for root, _, files in os.walk(STAGE_CLIPS):
        for f in files:
            if f.endswith(".mp4"):
                staged.add(f[:-4])

cached = set()
if STAGE_CACHE.is_dir():
    for f in os.listdir(STAGE_CACHE):
        if f.endswith(".mp4"):
            cached.add(f[:-4])

available = [r for r in q
             if r["record_id"] not in dead
             and r["record_id"] not in b1_ids
             and r["record_id"] not in staged]

batch = available[:200]
batch_vids = set(r["source_video_id"] for r in batch)
already_cached = batch_vids & cached
new_vids = batch_vids - cached

print(f"Recovery queue total: {len(q)}")
print(f"Dead train URLs: {len(dead)}")
print(f"Batch1 attempted: {len(b1_ids)}")
print(f"Staged clips: {len(staged)}")
print(f"Cached videos: {len(cached)}")
print(f"Available (not dead/batch1/staged): {len(available)}")
print(f"Selected batch: {len(batch)} records")
print(f"  By tier: {dict(Counter(r['priority_tier'] for r in batch))}")
print(f"  By class: {dict(sorted(Counter(r['class_directory'] for r in batch).items()))}")
print(f"  Distinct videos: {len(batch_vids)}")
print(f"  Already cached videos: {len(already_cached)}")
print(f"  New downloads needed: {len(new_vids)}")
print(f"  Distinct signers: {len(set(r['signer_id'] for r in batch))}")

# FFPATH check
for p in ["tools/ffmpeg/ffmpeg-9.0.1-essentials_build/bin", "tools/ffmpeg", "tools"]:
    if os.path.isfile(ROOT / p / "ffmpeg.exe"):
        print(f"ffmpeg.exe: {p}")
    if os.path.isfile(ROOT / p / "ffprobe.exe"):
        print(f"ffprobe.exe: {p}")
