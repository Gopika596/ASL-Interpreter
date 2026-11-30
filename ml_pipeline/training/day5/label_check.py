#!/usr/bin/env python
"""Task 2.8: record visual label verdicts for acquired clips.

Automated gates cannot tell whether a clip shows the sign its WLASL record
claims, so every accepted clip is rendered to a contact sheet and inspected by
hand. This script applies those verdicts, deletes the sequences that failed, and
is the gate that decides which acquisitions are actually usable.

Until a clip's `label_status` is "confirmed" it is excluded from the coverage
report, so an unreviewed clip can never quietly inflate a class's sample count.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
PROGRESS = OUT_DIR / "acquisition_progress.json"
NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
VERDICTS = OUT_DIR / "label_verdicts.json"


def main():
    ap = argparse.ArgumentParser(description="Apply visual label verdicts")
    ap.add_argument("--verdicts", type=Path, default=VERDICTS,
                    help="JSON: {'<gloss>|<source>|<video_id>|<start>': "
                         "{'verdict': 'confirmed'|'rejected', 'evidence': str}}")
    ap.add_argument("--apply", action="store_true",
                    help="delete rejected sequences; without it, only report")
    args = ap.parse_args()

    results = json.loads(PROGRESS.read_text(encoding="utf-8"))
    if not args.verdicts.is_file():
        pending = [r for r in results if r.get("accepted")]
        print(f"no verdict file yet ({args.verdicts.name}); "
              f"{len(pending)} clips awaiting review:")
        for r in pending:
            print(f"  {r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
                  f"   sheet={r.get('contact_sheet')}")
        return 0

    verdicts = json.loads(args.verdicts.read_text(encoding="utf-8"))
    confirmed = rejected = unreviewed = unverified = 0
    need_reacquire = []
    for r in results:
        key = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        v = verdicts.get(key)
        if v is None:
            if r.get("accepted"):
                r["label_status"] = "unreviewed"
                unreviewed += 1
            continue
        r["label_status"] = v["verdict"]
        r["label_evidence"] = v.get("evidence", "")
        if v["verdict"] == "confirmed":
            confirmed += 1
            # The verdict file is authoritative. A previous run may have
            # rejected this clip as a duplicate of the very file we already
            # hold, so re-assert acceptance and confirm the file is present.
            path = NPY_DIR / (f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                              f"{r['frame_start']}.npy")
            if path.is_file():
                r["accepted"] = True
                r["verdict"] = "VERIFIED"
                r["sequence"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            else:
                r["accepted"] = False
                r["verdict"] = "NEEDS_REACQUISITION"
                need_reacquire.append(key)
            continue
        if v["verdict"] == "unverified":
            # Retained in the isolated tree, but excluded from every usable
            # count. Deleting it would discard a clip that may yet be
            # verifiable; counting it would inflate a class with a label no one
            # has established.
            unverified += 1
            if not r.get("accepted"):
                path = NPY_DIR / (f"{r['gloss']}_{r['source']}_{r['video_id']}_"
                                  f"{r['frame_start']}.npy")
                if path.is_file():
                    r["accepted"] = True
                    r["sequence"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            continue
        # only an explicit rejection destroys the clip
        rejected += 1
        r["verdict"] = f"REJECTED: visual label check - {v.get('evidence','')[:120]}"
        r["accepted"] = False
        if args.apply:
            for base in (NPY_DIR, RAW_DIR):
                for f in base.glob(f"{r['gloss']}_{r['source']}_{r['video_id']}_*"):
                    f.unlink()

    PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"confirmed: {confirmed}  rejected: {rejected}  "
          f"unverified (kept, not counted): {unverified}  unreviewed: {unreviewed}")
    still = [r for r in results if r.get("accepted")
             and r.get("label_status") not in ("confirmed",)]
    if still:
        print(f"\n{len(still)} accepted clips are NOT label-confirmed "
              f"(excluded from usable counts):")
        for r in still:
            print(f"  {r['gloss']:<12}{r['source']:<11}{r['video_id']} "
                  f"{r['frame_start']}  [{r.get('label_status')}]")
    if args.apply and rejected:
        print(f"\ndeleted {rejected} rejected sequence(s) and their raw clips")
    if need_reacquire:
        print(f"\n{len(need_reacquire)} confirmed clip(s) missing from disk, "
              f"re-run acquire.py to restore:")
        for k in need_reacquire:
            print(f"  {k}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
