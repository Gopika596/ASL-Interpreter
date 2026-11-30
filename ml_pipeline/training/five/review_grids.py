#!/usr/bin/env python
"""Task 3: render per-class review grids for the five classes.

Each row is one accepted clip, showing three frames spanning the retained
hand-present run -- the frames that actually carry the sequence, not the
lead-in of a whole-video dictionary clip. The gloss name is in the filename
and in the accompanying index, so a reviewer can judge the sign, not just
inspect that hands were detected.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FF = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROG = ROOT / "ml_pipeline" / "models" / "five_classes" / "acquisition_progress.json"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "five_classes"
OUT = ROOT / "_five_frames" / "review"
TILE_W, TILE_H, N, PER_ROW = 250, 178, 3, 3


def main():
    recs = [r for r in json.loads(PROG.read_text(encoding="utf-8"))
            if r.get("accepted")]
    want = sys.argv[1] if len(sys.argv) > 1 else None
    if want:
        recs = [r for r in recs if r["gloss"] == want.upper()]
    OUT.mkdir(parents=True, exist_ok=True)
    files = {f.name: f for f in RAW.glob("*.mp4")}
    print(f"{len(recs)} accepted clips"
          + (f" for {want.upper()}" if want else ""))
    rows = [recs[i:i + PER_ROW] for i in range(0, len(recs), PER_ROW)]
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
        g = len(labels)
        out = OUT / f"{(want or 'all').lower()}_{ri:02d}.png"
        cmd = [str(FF), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", ";".join(filters) + ";"
            + "".join(f"[v{i}]" for i in range(g)) + f"vstack=inputs={g}[v]",
            "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=900)
        print(f"{out.name}: " + " | ".join(labels))


if __name__ == "__main__":
    main()
