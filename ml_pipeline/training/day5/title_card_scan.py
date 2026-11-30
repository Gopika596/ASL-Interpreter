#!/usr/bin/env python
"""Data-quality gate: detect glossary title cards inside a clip's window.

northtexas and asl5200 are vocabulary compilations. Each sign is introduced by
a dark title card carrying the word in thin white lettering. When a WLASL frame
index is wrong the window straddles a word boundary and the sign is silently
mislabelled -- and the title card is right there in the frame.

Discriminator
-------------
A title card and a signer filmed on a black background are both mostly dark, so
mean brightness cannot separate them. What separates them is the *shape* of the
bright pixels: lettering is many small disconnected strokes, so the largest
connected bright region is a tiny fraction of the frame, whereas a signer's face
and hands form one solid region an order of magnitude larger.

Measured on known cases (largest bright component as a share of frame):
    title card "FINE"     0.0026
    title card "SPAGHETTI" 0.0035
    signer on black bg     0.0149

The gate is deliberately conservative: a clip containing ANY title-card-like
frame is flagged, because that alone proves the annotated window covers a word
boundary. It cannot tell which word, so it does not attempt OCR.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
PROGRESS = OUT_DIR / "acquisition_progress.json"
REPORT = OUT_DIR / "title_card_scan.json"

DARK_MEAN = 60.0        # only examine frames that are mostly background
MIN_BRIGHT_FRAC = 0.004  # there must be some lettering present
MAX_BLOB_FRAC = 0.008   # lettering only: no solid bright region
GRID = (320, 180)


def scan_video(path: Path, max_frames: int = 400) -> dict:
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = dark = 0
    hits, blobs = [], []
    i = 0
    while i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        n += 1
        gray = cv2.cvtColor(cv2.resize(frame, GRID, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if float(gray.mean()) >= DARK_MEAN:
            continue
        dark += 1
        _, bw = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)
        count, _, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
        if count <= 1:
            continue
        total = bw.sum() / 255.0 / gray.size
        blob = stats[1:, cv2.CC_STAT_AREA].max() / gray.size
        blobs.append(float(blob))
        if MIN_BRIGHT_FRAC <= total <= 0.35 and blob < MAX_BLOB_FRAC:
            hits.append(i - 1)
    cap.release()
    return {"frames_scanned": n, "dark_frames": dark,
            "title_card_frames": len(hits),
            "title_card_frame_indices": hits[:20],
            "min_largest_blob_frac": round(min(blobs), 5) if blobs else None,
            "max_largest_blob_frac": round(max(blobs), 5) if blobs else None,
            "has_title_card": bool(hits)}


def main():
    results = json.loads(PROGRESS.read_text(encoding="utf-8"))
    rows = []
    flagged = 0
    for r in results:
        if not r.get("accepted"):
            continue
        raw = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
               / f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                 f"{r['frame_start']}-{r['frame_end']}.mp4")
        if not raw.is_file():
            continue
        scan = scan_video(raw)
        key = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        rows.append({"key": key, "gloss": r["gloss"], "source": r["source"],
                     "raw": str(raw.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                     **scan})
        if scan["has_title_card"]:
            flagged += 1
        r["title_card_scan"] = scan

    REPORT.write_text(json.dumps({"scanned": len(rows), "flagged": flagged,
                                  "rows": rows}, indent=2), encoding="utf-8")
    PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"scanned {len(rows)} accepted clips; {flagged} contain a title card")
    print(f"\n{'CLIP':<34}{'FRAMES':>7}{'CARDS':>7}  VERDICT")
    for row in rows:
        print(f"{row['key']:<34}{row['frames_scanned']:>7}"
              f"{row['title_card_frames']:>7}  "
              f"{'FLAGGED: window spans a word boundary' if row['has_title_card'] else 'clean'}")


if __name__ == "__main__":
    raise SystemExit(main())
