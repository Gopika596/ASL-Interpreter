#!/usr/bin/env python
"""Render the first frame of every accepted clip as a labelled grid.

northtexas videos are glossary compilations that open each sign with a title
card naming the word. A clip whose annotated window opens on a DIFFERENT title
card is mislabelled, and the card is definitive evidence that the automated
gates cannot catch.
"""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FFMPEG = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROGRESS = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
OUT = PROJECT_ROOT / "_day5_frames" / "firstframes"
TILE_W = 220
PER_ROW = 6


def main():
    recs = [r for r in json.loads(PROGRESS.read_text(encoding="utf-8"))
            if r.get("accepted")]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        recs = [r for r in recs if r["source"] == only]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [recs[i:i + PER_ROW] for i in range(0, len(recs), PER_ROW)]
    print(f"{len(recs)} clips, {len(rows)} rows")
    for gi, group in enumerate(rows, 1):
        inputs, filters, labels = [], [], []
        for r in group:
            raw = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
                   / f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                     f"{r['frame_start']}-{r['frame_end']}.mp4")
            inputs += ["-i", str(raw)]
            filters.append(f"[{len(filters)}:v]select='eq(n\\,0)+eq(n\\,2)+eq(n\\,4)',"
                           f"scale={TILE_W}:-1,tile=3x1[v{len(filters)}]")
            labels.append(f"{r['gloss']}/{r['source']}")
        fc = ";".join(filters)
        out = OUT / f"ff_{gi:02d}.png"
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", fc + ";" + "".join(f"[v{i}]" for i in range(len(group)))
            + "vstack=inputs=" + str(len(group)) + "[v]",
            "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=600)
        print(f"  {out.name}: {' | '.join(labels)}")


if __name__ == "__main__":
    raise SystemExit(main())
