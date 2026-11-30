#!/usr/bin/env python
"""Render review sheets for accepted Day 6 clips using the RETAINED sign run.

A whole-video dictionary clip contains lead-in, the sign, and lead-out, so
sampling frames 0/4/8 shows a signer at rest and tells a reviewer nothing. The
frames that actually carry the sequence are the contiguous hand-present run the
quality gate retained, so the sheet is drawn from those.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FF = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROGRESS = ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "acquisition_progress.json"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day6"
OUT = ROOT / "_day6_frames" / "verify"
TILE_W, TILE_H, N, PER_ROW = 230, 164, 3, 4


def main():
    start, count = int(sys.argv[1]) if len(sys.argv) > 1 else 0, \
        int(sys.argv[2]) if len(sys.argv) > 2 else 12
    d = json.loads(PROGRESS.read_text(encoding="utf-8"))
    acc = [r for r in d if r.get("accepted")]
    slice_ = acc[start:start + count]
    files = {f.name: f for f in RAW.glob("*.mp4")}
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(slice_)} clips from index {start}")
    rows = [slice_[i:i + PER_ROW] for i in range(0, len(slice_), PER_ROW)]
    for ri, row in enumerate(rows, 1):
        inputs, filters, labels = [], [], []
        for k, r in enumerate(row):
            key = f"{r['gloss'].lower()}_{r['source']}_{r['video_id']}_"
            name = next((n for n in files if n.startswith(key)), None)
            if name is None:
                continue
            run = (r.get("quality") or {}).get("run_frames") or [0, 0]
            lo, hi = run
            picks = [lo + round(t * (hi - lo) / (N - 1)) for t in range(N)]
            sel = "+".join(f"eq(n\\,{p})" for p in picks)
            inputs += ["-i", str(files[name])]
            filters.append(f"[{k}:v]select={sel},scale={TILE_W}:{TILE_H},"
                           f"setsar=1,tile={N}x1[v{k}]")
            labels.append(f"{r['gloss']}/{r['source']}")
        if not labels:
            continue
        fc = ";".join(filters)
        g = len(labels)
        out = OUT / f"run_{start + (ri - 1) * PER_ROW:03d}.png"
        cmd = [str(FF), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", fc + ";" + "".join(f"[v{i}]" for i in range(g))
            + f"vstack=inputs={g}[v]", "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=900)
        print(f"{out.name}: " + " | ".join(labels))


if __name__ == "__main__":
    main()