#!/usr/bin/env python
"""Compose per-clip contact sheets into multi-clip review grids.

One image per review pass instead of one per clip. Each cell is a short strip
from a single clip, so a reviewer can still see the handshape and location for
every clip in the grid.
"""
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FRAMES = PROJECT_ROOT / "_day5_frames"
OUT = PROJECT_ROOT / "_day5_frames" / "grids"
FFMPEG = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROGRESS = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
PER_CELL = 3
TILE_W = 250


def cell_filter(video: Path, n: int = PER_CELL) -> str:
    import cv2
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    total = max(total, 1)
    picks = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
    return "+".join(f"eq(n\\,{p})" for p in picks)


def main():
    recs = [r for r in json.loads(PROGRESS.read_text(encoding="utf-8"))
            if r.get("accepted")]
    OUT.mkdir(parents=True, exist_ok=True)
    per_grid = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    grids = [recs[i:i + per_grid] for i in range(0, len(recs), per_grid)]
    print(f"{len(recs)} clips -> {len(grids)} grids of {per_grid}")
    for gi, group in enumerate(grids, 1):
        inputs, filters, labels = [], [], []
        for r in group:
            stem = f"{r['gloss']}_{r['source']}_{r['video_id']}_{r['frame_start']}"
            raw = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
                   / f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                     f"{r['frame_start']}-{r['frame_end']}.mp4")
            if not raw.is_file():
                print(f"  missing raw for {stem}")
                return 1
            inputs += ["-i", str(raw)]
            filters.append(f"[{len(filters)}:v]select='{cell_filter(raw)}',"
                           f"scale={TILE_W}:-1,tile={PER_CELL}x1[v{len(filters)}]")
            labels.append(stem)
        fc = ";".join(filters)
        out = OUT / f"grid_{gi:02d}.png"
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", fc + ";" + "".join(f"[v{i}]" for i in range(len(group)))
            + "vstack=inputs=" + str(len(group)) + "[v]",
            "-map", "[v]", "-frames:v", "1", str(out)]
        subprocess.run(cmd, capture_output=True, timeout=600)
        print(f"  {out.name}: {' | '.join(labels)}")


if __name__ == "__main__":
    raise SystemExit(main())
