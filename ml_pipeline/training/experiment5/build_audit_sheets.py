#!/usr/bin/env python
"""Experiment 5, Batch 1: build visual-audit contact sheets.

Reads the 39 staged clips and writes JPEG contact sheets for human/visual
inspection. It is a **derivative generator only**: it never writes to a source
clip, never hashes test content, and runs no detector, no extractor, no builder
and no training.

Sampling strategy
-----------------
``FRAMES_PER_CLIP`` evenly spaced frames across the clip's full duration,
including the first and last frame. Even spacing (rather than a leading burst)
is what makes the sheet show the *whole* annotated action, which is the thing the
audit has to judge. Frame timestamps are printed under each frame so a reviewer
can see where in the annotated window it came from.

The audit reads sheets in two passes: the flagged clips first, then the rest.
Derivatives land only under ``exp_100_recovery_ledger_batch1/visual_audit/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
CLIPS = BATCH / "staging" / "clips"
REPORT = BATCH / "retrieval_report" / "retrieval_report.json"
OUT = BATCH / "visual_audit"
SHEETS = OUT / "contact_sheets"

FRAMES_PER_CLIP = 6
CLIPS_PER_SHEET = 5
FRAME_W = 230
FRAME_H = 175          # per frame cell, letterboxed
LABEL_H = 22           # caption strip under each row
JPEG_QUALITY = 92


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_frames(path: Path, n: int = FRAMES_PER_CLIP) -> list:
    """Evenly spaced frames across the whole clip, as (index, seconds, bgr)."""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return []
    if total <= 0:
        total = len(frames)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    out = []
    for i in idx:
        secs = (i / fps) if fps > 0 else None
        out.append((int(i), secs, frames[i]))
    return out


def fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Letterbox into a fixed cell so sheets are a uniform grid."""
    ih, iw = img.shape[:2]
    scale = min(w / iw, h / ih)
    nw, nh = max(int(iw * scale), 1), max(int(ih * scale), 1)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 24, np.uint8)
    y0, x0 = (h - nh) // 2, (w - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def _put(img, text, org, scale=0.42, color=(235, 235, 235), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                thick, cv2.LINE_AA)


def build_sheet(rows: list, title: str) -> np.ndarray:
    """One row per clip: `FRAMES_PER_CLIP` frames plus a caption strip."""
    row_h = FRAME_H + LABEL_H
    head = 34
    width = FRAMES_PER_CLIP * FRAME_W
    height = head + row_h * len(rows)
    sheet = np.full((height, width, 3), 18, np.uint8)
    _put(sheet, title, (8, 22), scale=0.6, color=(255, 255, 255), thick=1)

    for r, (clip_id, cls, frames, note) in enumerate(rows):
        y = head + r * row_h
        _put(sheet, f"{r + 1}. {clip_id}  [{cls}]", (6, y + 14),
             scale=0.46, color=(120, 235, 255), thick=1)
        for c in range(FRAMES_PER_CLIP):
            x = c * FRAME_W
            if c < len(frames):
                idx, secs, img = frames[c]
                sheet[y + 18:y + 18 + FRAME_H, x:x + FRAME_W] = fit(img, FRAME_W,
                                                                     FRAME_H)
                cv2.rectangle(sheet, (x, y + 18), (x + FRAME_W - 1,
                                                   y + 18 + FRAME_H - 1),
                              (60, 60, 60), 1)
                label = f"f{idx}"
                if secs is not None:
                    label += f" {secs:.2f}s"
                _put(sheet, label, (x + 4, y + 18 + FRAME_H - 6), scale=0.4,
                     color=(200, 200, 200))
            else:
                _put(sheet, "no frame", (x + 40, y + 18 + 90), scale=0.5,
                     color=(90, 90, 90))
        if note:
            _put(sheet, note, (6, y + FRAME_H + 13), scale=0.4,
                 color=(150, 200, 150))
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    flagged = {c["record_id"] for c in report["visual_inspection_list"]["clips"]}
    rows_meta = []
    for line in (BATCH / "retrieval_report" / "retrieval_clips.csv").read_text(
            encoding="utf-8").splitlines()[1:]:
        f = line.split(",")
        rows_meta.append({"record_id": f[0], "class": f[1],
                          "path": ROOT / f[4], "sha256": f[6],
                          "seconds": float(f[7]), "motion": float(f[14])})

    out = args.out.resolve()
    sheets_dir = out / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"sampling": {
        "frames_per_clip": FRAMES_PER_CLIP,
        "strategy": "evenly spaced across the full clip, first and last included",
        "clips_per_sheet": CLIPS_PER_SHEET,
        "frame_cell": [FRAME_W, FRAME_H],
        "jpeg_quality": JPEG_QUALITY,
    }, "sheets": [], "clips": []}

    passes = [("flagged", [m for m in rows_meta if m["record_id"] in flagged]),
              ("remaining", [m for m in rows_meta
                             if m["record_id"] not in flagged])]

    for pass_name, items in passes:
        for start in range(0, len(items), CLIPS_PER_SHEET):
            chunk = items[start:start + CLIPS_PER_SHEET]
            rows = []
            for m in chunk:
                frames = sample_frames(m["path"])
                note = (f"flagged={m['record_id'] in flagged} "
                        f"dur={m['seconds']:.2f}s motion={m['motion']:.2f}")
                rows.append((m["record_id"], m["class"], frames, note))
                manifest["clips"].append({
                    "record_id": m["record_id"], "class": m["class"],
                    "pass": pass_name,
                    "clip_path": rel(m["path"]),
                    "clip_sha256_before": m["sha256"],
                    "frames_sampled": len(frames),
                    "requested_seconds": m["seconds"],
                    "motion_mean": m["motion"],
                })
            idx = start // CLIPS_PER_SHEET + 1
            title = (f"E5 Batch 1 visual audit - {pass_name} pass "
                     f"- sheet {idx} - clips {chunk[0]['record_id']} .. "
                     f"{chunk[-1]['record_id']}")
            sheet = build_sheet(rows, title)
            name = f"sheet_{pass_name}_{idx:02d}.jpg"
            path = sheets_dir / name
            cv2.imwrite(str(path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY),
                                            JPEG_QUALITY])
            manifest["sheets"].append({
                "name": name, "pass": pass_name,
                "record_ids": [m["record_id"] for m in chunk],
                "shape": [int(sheet.shape[1]), int(sheet.shape[0])],
                "bytes": path.stat().st_size,
            })
            print(f"  {name:<28} {len(chunk)} clips  "
                  f"{sheet.shape[1]}x{sheet.shape[0]}  "
                  f"{path.stat().st_size / 1024:.0f} KB")

    (out / "contact_sheet_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n  sheets      {len(manifest['sheets'])}")
    print(f"  clips       {len(manifest['clips'])}")
    print(f"  derivatives {rel(sheets_dir)}")
    print(f"  manifest    {rel(out / 'contact_sheet_manifest.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())