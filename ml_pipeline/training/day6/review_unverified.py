#!/usr/bin/env python
"""Task 3: re-review the 24 unverified Day 5 clips with decisive evidence.

The title-card gate is used as a FLAG here, not an automatic rejection: a
card inside a window proves the window spans a word boundary, but a clip with
no card is not thereby wrong.

For each unverified clip this produces, in one review image per clip:
  * four frames across the retained hand-present run (the sign itself)
  * the glossary title card immediately preceding the run, when one exists,
    which names the word outright and is decisive evidence

Writes a review sheet per clip plus an index the reviewer can annotate.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FFMPEG = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe"
PROGRESS = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
DAY5_RAW = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
OUT = PROJECT_ROOT / "_day6_frames" / "review24"
INDEX = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "review24_index.json"

GRID = (320, 180)
DARK_MEAN = 60.0
MIN_BRIGHT_FRAC = 0.004
MAX_BLOB_FRAC = 0.008


def is_card(gray) -> bool:
    import cv2
    import numpy as np
    if float(gray.mean()) >= DARK_MEAN:
        return False
    _, bw = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return False
    total = bw.sum() / 255.0 / gray.size
    blob = st[1:, cv2.CC_STAT_AREA].max() / gray.size
    return MIN_BRIGHT_FRAC <= total <= 0.35 and blob < MAX_BLOB_FRAC


def scan(raw: Path, run_start: int) -> dict:
    """Title-card frames anywhere, and the last one before the run."""
    import cv2
    cap = cv2.VideoCapture(str(raw))
    i = 0
    cards, last_before = [], None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(f, GRID, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if is_card(gray):
            cards.append(i)
            if last_before is None and i < run_start:
                last_before = i
        i += 1
    cap.release()
    return {"frames": i, "card_frames": cards,
            "last_card_before_run": last_before,
            "flag": "title card inside window" if cards else "no title card"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = json.loads(PROGRESS.read_text(encoding="utf-8"))
    todo = [r for r in recs
            if r.get("accepted") and r.get("label_status") == "unverified"]
    print(f"{len(todo)} unverified clips to re-review")

    index = []
    for r in todo:
        raw = DAY5_RAW / (f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                          f"{r['frame_start']}-{r['frame_end']}.mp4")
        if not raw.is_file():
            print(f"  missing raw: {raw.name}")
            continue
        q = r.get("quality") or {}
        run = q.get("run_frames") or [0, 0]
        s = scan(raw, run[0])
        sheet = OUT / f"{r['gloss']}_{r['source']}_{r['frame_start']}.png"
        # four frames spanning the retained run
        lo, hi = run
        picks = [lo + round(i * (hi - lo) / 3) for i in range(4)]
        sel = "+".join(f"eq(n\\,{p})" for p in picks)
        cmd = [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y",
               "-i", str(raw), "-vf", f"select='{sel}',scale=340:192,setsar=1,"
               f"tile=4x1[strip]", "-map", "[strip]", "-frames:v", "1", str(sheet)]
        subprocess.run(cmd, capture_output=True, timeout=600)
        index.append({
            "key": f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}",
            "gloss": r["gloss"], "source": r["source"],
            "video_id": r["video_id"],
            "frames": [r["frame_start"], r["frame_end"]],
            "run_frames": run,
            "run_picks": picks,
            "title_card": s,
            "sheet": str(sheet.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "day5_evidence": r.get("label_evidence", ""),
        })
        print(f"  {r['gloss']:<12}{r['source']:<11}{r['frame_start']:<6}"
              f"{s['flag']:<28}cards={s['card_frames'][:6]}")

    INDEX.write_text(json.dumps(index, indent=2), encoding="utf-8")
    flagged = sum(1 for i in index if i["title_card"]["card_frames"])
    with_card_before = sum(1 for i in index
                           if i["title_card"]["last_card_before_run"] is not None)
    print(f"\n{flagged}/{len(index)} contain a title card "
          f"(FLAG, not rejection)")
    print(f"{with_card_before}/{len(index)} have a named card before the run "
          f"(decisive if readable)")
    print(f"wrote {INDEX}")


if __name__ == "__main__":
    raise SystemExit(main())
