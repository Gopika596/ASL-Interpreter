#!/usr/bin/env python
"""Task 2.8 helper: extract the glossary title card that introduces each sign.

In a vocabulary compilation the layout is: [title card naming the word] then
[the signer performs the sign]. The card immediately before the hand-present
run therefore states the word that follows. Cropping that card and reading it is
decisive label evidence, and it is available for every clip drawn from a
glossary video.

The card is chosen as the LAST title-card frame before the retained run, since
earlier cards belong to previous words.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FFMPEG = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROGRESS = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
OUT = PROJECT_ROOT / "_day5_frames" / "cards"
RAW = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
CARD_W = 460
CARD_H = 280
PER_ROW = 5

DARK_MEAN = 60.0
MIN_BRIGHT_FRAC = 0.004
MAX_BLOB_FRAC = 0.008
GRID = (320, 180)


def is_card(gray: np.ndarray) -> bool:
    if float(gray.mean()) >= DARK_MEAN:
        return False
    _, bw = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if count <= 1:
        return False
    total = bw.sum() / 255.0 / gray.size
    blob = stats[1:, cv2.CC_STAT_AREA].max() / gray.size
    return MIN_BRIGHT_FRAC <= total <= 0.35 and blob < MAX_BLOB_FRAC


def card_before_run(path: Path, run_start: int) -> tuple[bool, int]:
    """Index of the last title-card frame strictly before the hand-present run."""
    cap = cv2.VideoCapture(str(path))
    i, last = 0, None
    while i < run_start + 1:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame, GRID, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if is_card(gray):
            last = i
        i += 1
    cap.release()
    return (last is not None), (last if last is not None else -1)


def main():
    recs = [r for r in json.loads(PROGRESS.read_text(encoding="utf-8"))
            if r.get("accepted")]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    if only:
        recs = [r for r in recs if r["source"] == only]
    OUT.mkdir(parents=True, exist_ok=True)

    found, missing = [], []
    for r in recs:
        raw = (RAW / f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                     f"{r['frame_start']}-{r['frame_end']}.mp4")
        run_start = (r.get("quality") or {}).get("run_frames", [0, 0])[0]
        ok, idx = card_before_run(raw, max(run_start, 1))
        r["title_card_index"] = idx if ok else None
        (found if ok else missing).append((r, raw, idx))

    print(f"{len(found)} clips have a preceding title card, {len(missing)} do not")
    if missing:
        print("  no card (sign must be recognised visually):")
        for r, _, _ in missing:
            print(f"    {r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}")

    rows = [found[i:i + PER_ROW] for i in range(0, len(found), PER_ROW)]
    for gi, group in enumerate(rows, 1):
        inputs, filters, labels = [], [], []
        for r, raw, idx in group:
            inputs += ["-i", str(raw)]
            # fixed height: sources differ in aspect ratio and hstack requires
            # every input to have identical dimensions
            filters.append(f"[{len(filters)}:v]select='eq(n\\,{max(idx,0)})',"
                           f"scale={CARD_W}:{CARD_H},setsar=1[v{len(filters)}]")
            labels.append(f"{r['gloss']}/{r['source']}")
        fc = ";".join(filters)
        out = OUT / f"cards_{gi:02d}.png"
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y"] + inputs + [
            "-filter_complex", fc + ";" + "".join(f"[v{i}]" for i in range(len(group)))
            + f"hstack=inputs={len(group)}[v]", "-map", "[v]", "-frames:v", "1", str(out)]
        pr = subprocess.run(cmd, capture_output=True, timeout=600)
        if not out.is_file():
            print(f"  FAILED {out.name}: {pr.stderr.decode()[:200]}")
        else:
            print(f"  {out.name}: {' | '.join(labels)}")

    index = {f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}": idx
             for r, _, idx in found}
    (OUT / "card_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"wrote card_index.json ({len(index)} entries)")


if __name__ == "__main__":
    raise SystemExit(main())
