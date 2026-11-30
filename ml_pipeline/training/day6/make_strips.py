#!/usr/bin/env python
"""Render the 24 unverified clips as labelled review grids (sign strips)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FF = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
IDX = ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "review24_index.json"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
OUT = ROOT / "_day6_frames" / "strips"
TILE_W, TILE_H, N = 250, 178, 3
PER_ROW = 4


def main():
    idx = json.loads(IDX.read_text(encoding="utf-8"))
    want = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    rows = [i for i in idx if not want or i["gloss"] in want]
    OUT.mkdir(parents=True, exist_ok=True)
    groups = [rows[i:i + PER_ROW] for i in range(0, len(rows), PER_ROW)]
    for gi, g in enumerate(groups, 1):
        inputs, filters, labels = [], [], []
        for k, i in enumerate(g):
            p = RAW / (f"{i['gloss']}_{i['source']}_{i['video_id']}_"
                       f"{i['frames'][0]}-{i['frames'][1]}.mp4")
            lo, hi = i["run_frames"]
            picks = [lo + round(t * (hi - lo) / (N - 1)) for t in range(N)]
            sel = "+".join(f"eq(n\\,{x})" for x in picks)
            inputs += ["-i", str(p)]
            filters.append(f"[{k}:v]select='{sel}',scale={TILE_W}:{TILE_H},"
                          f"setsar=1,tile={N}x1[v{k}]")
            labels.append(f"{i['gloss']}/{i['source']}")
        fc = ";".join(filters)
        out = OUT / f"strip_{gi:02d}.png"
        cmd = [str(FF), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", fc + ";" + "".join(f"[v{k}]" for k in range(len(g)))
            + f"vstack=inputs={len(g)}[v]", "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=600)
        print(f"{out.name}: " + " | ".join(labels))


if __name__ == "__main__":
    main()
