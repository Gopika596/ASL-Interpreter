#!/usr/bin/env python
"""Render review grids for the official MS-ASL NURSE train clips.

Each row is one clip: three frames spanning the retained hand-present run, i.e.
the frames the extracted sequence actually contains. The window came from the
official MS-ASL manifest, so the label is authoritative; but vocabulary videos
carry many words in sequence, so a window can still land on a neighbour. This
is the check that catches that.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FF = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROG = ROOT / "ml_pipeline" / "models" / "final100" / "nurse_acquisition_progress.json"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "final100"
OUT = ROOT / "_final100_frames" / "review"
TILE_W, TILE_H, N, PER_ROW = 230, 164, 3, 3


def main():
    recs = [r for r in json.loads(PROG.read_text(encoding="utf-8"))
            if r.get("accepted")]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [recs[i:i + PER_ROW] for i in range(0, len(recs), PER_ROW)]
    print(f"{len(recs)} accepted clips -> {len(rows)} grids")
    for ri, row in enumerate(rows, 1):
        inputs, filters, labels = [], [], []
        for k, r in enumerate(row):
            f = RAW / f"{r['record_id']}.mp4"
            if not f.is_file():
                continue
            run = (r.get("quality") or {}).get("run_frames") or [0, 0]
            lo, hi = run
            picks = [lo + round(t * (hi - lo) / (N - 1)) for t in range(N)]
            sel = "+".join(f"eq(n\\,{p})" for p in picks)
            inputs += ["-i", str(f)]
            filters.append(f"[{k}:v]select={sel},scale={TILE_W}:{TILE_H},"
                           f"setsar=1,tile={N}x1[v{k}]")
            labels.append(f"{r['record_id']}")
        if not labels:
            continue
        g = len(labels)
        out = OUT / f"nurse_{ri:02d}.png"
        cmd = [str(FF), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", ";".join(filters) + ";"
            + "".join(f"[v{i}]" for i in range(g)) + f"vstack=inputs={g}[v]",
            "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=900)
        print(f"{out.name}: " + " | ".join(labels))


if __name__ == "__main__":
    main()