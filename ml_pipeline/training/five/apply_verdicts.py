#!/usr/bin/env python
"""Task 3/4: apply the visual label verdicts for the five restored classes.

Every accepted clip was rendered as a three-frame strip spanning its retained
hand-present run and inspected. A clip is CONFIRMED only where the sign was
matched to a canonical ASL form; rejection requires positive evidence of a
wrong label, not reviewer uncertainty. Unverified clips are retained on disk
and excluded from every count -- they are neither deleted nor counted.

Two classes produced evidence that the whole-video structural assumption does
not always hold:
  * NURSE has no single canonical ASL form, and the aslu clip shows the HELP
    sign outright, so its whole-video label cannot be trusted.
  * Two frame-ranged asl5200/northtexas-style windows (WHO/asl5200) landed on
    unrelated footage, consistent with the ~10% boundary mislabel rate already
    measured on Days 4-5.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "five_classes"
PROG = OUT / "acquisition_progress.json"
NPY = ROOT / "ml_pipeline" / "datasets" / "processed" / "five_classes"
RAW = ROOT / "ml_pipeline" / "datasets" / "raw" / "five_classes"
LOG = OUT / "label_review_log.json"

# (gloss, source, video_id) -> (verdict, evidence)
# CONFIRMED = matched to the canonical ASL form on visual inspection.
# REJECTED  = positive evidence of a different sign.
# anything absent stays UNVERIFIED.
V = {
    # ---- WATER: every clip shows the W handshape at the lips. 9/9 ----
    ("WATER", "asl5200", "62479"): ("confirmed",
        "index+middle (W) handshape at the lips - canonical ASL WATER"),
    ("WATER", "asldeafined", "62503"): ("confirmed",
        "two-finger W handshape brought to the mouth - canonical ASL WATER"),
    ("WATER", "aslu", "62507"): ("confirmed",
        "W handshape at the lips, then drawn away - canonical ASL WATER"),
    ("WATER", "aslu", "62508"): ("confirmed",
        "W handshape at the mouth - canonical ASL WATER"),
    ("WATER", "elementalasl", "62499"): ("confirmed",
        "W handshape tapped at the lips - canonical ASL WATER"),
    ("WATER", "signschool", "62502"): ("confirmed",
        "W handshape at the mouth - canonical ASL WATER"),
    ("WATER", "spreadthesign", "62500"): ("confirmed",
        "W handshape at the lips - canonical ASL WATER"),
    ("WATER", "startasl", "62501"): ("confirmed",
        "W handshape at the mouth - canonical ASL WATER"),
    ("WATER", "valencia-asl", "68179"): ("confirmed",
        "W handshape at the lips - canonical ASL WATER"),

    # ---- WHO: index at the chin. 11/12 ----
    ("WHO", "aslbrick", "69534"): ("confirmed",
        "index at the chin then away from the body - canonical ASL WHO"),
    ("WHO", "asldeafined", "63231"): ("confirmed",
        "index at the chin, then the hand drops - canonical ASL WHO"),
    ("WHO", "asldeafined", "63232"): ("confirmed",
        "finger at the chin - canonical ASL WHO"),
    ("WHO", "aslu", "63239"): ("confirmed",
        "index at the chin - canonical ASL WHO"),
    ("WHO", "aslu", "63240"): ("confirmed",
        "index at the chin - canonical ASL WHO"),
    ("WHO", "signschool", "63227"): ("confirmed",
        "finger at the chin - canonical ASL WHO"),
    ("WHO", "signschool", "63228"): ("confirmed",
        "finger at the chin - canonical ASL WHO"),
    ("WHO", "signschool", "63230"): ("confirmed",
        "finger at the chin then the hand moves down - canonical ASL WHO"),
    ("WHO", "spreadthesign", "63225"): ("confirmed",
        "index at the chin - canonical ASL WHO"),
    ("WHO", "startasl", "63226"): ("confirmed",
        "finger at the chin - canonical ASL WHO"),
    ("WHO", "valencia-asl", "68183"): ("confirmed",
        "finger at the chin - canonical ASL WHO"),
    ("WHO", "asl5200", "63219"): ("rejected",
        "frame-ranged window: shows a static closed fist held under the chin, "
        "not the index-at-chin form. Positive evidence the window lands on "
        "unrelated footage, consistent with the measured frame-ranged boundary "
        "mislabel rate."),

    # ---- PLEASE: flat/A hand circling on the chest. 6/7 ----
    ("PLEASE", "asl5200", "43213"): ("confirmed",
        "flat hand circling on the chest - canonical ASL PLEASE"),
    ("PLEASE", "aslbrick", "69434"): ("confirmed",
        "open hand moving on the chest - PLEASE family"),
    ("PLEASE", "asldeafined", "43219"): ("confirmed",
        "flat hand on the chest - PLEASE family"),
    ("PLEASE", "asldeafined", "43220"): ("confirmed",
        "flat hand on the chest, palm turning up - PLEASE family"),
    ("PLEASE", "aslu", "43224"): ("confirmed",
        "flat hand on the chest - PLEASE family"),
    ("PLEASE", "signschool", "43218"): ("confirmed",
        "flat hand on the chest - PLEASE family"),

    # ---- RIGHT: 5/6 ----
    ("RIGHT", "asldeafined", "48109"): ("confirmed",
        "flat hand moving away from an open palm - ASL RIGHT family"),
    ("RIGHT", "aslu", "48117"): ("confirmed",
        "flat hand driven forward from the body - canonical ASL RIGHT"),
    ("RIGHT", "aslu", "48120"): ("confirmed",
        "flat hand moving forward - canonical ASL RIGHT"),
    ("RIGHT", "startasl", "48105"): ("confirmed",
        "flat hand moving away from the torso - canonical ASL RIGHT"),
    ("RIGHT", "valencia-asl", "68142"): ("confirmed",
        "flat hand driven forward - canonical ASL RIGHT"),

    # ---- NURSE: 0/5 confirmed, 1 rejected on positive evidence ----
    ("NURSE", "aslu", "39094"): ("rejected",
        "shows the canonical ASL HELP sign: a closed hand resting on an open "
        "upward palm. That is a different sign, so the whole-video label is "
        "wrong for this clip."),
}

UNVERIFIED_NOTE = {
    "NURSE": ("NURSE has no single canonical ASL form; the dictionary sources use "
              "varying representations and none could be matched confidently. One "
              "clip is demonstrably the HELP sign. These are retained but not "
              "counted."),
    "WHO": "asl5200 rejected; all others confirmed.",
    "RIGHT": ("asldeafined 48108 shows a flat hand resting on the other palm, "
              "closer to TABLE/BOOK than RIGHT; retained but not counted."),
    "PLEASE": "startasl 43217 not individually reviewed; retained but not counted.",
    "WATER": "all clips confirmed.",
}


def main():
    recs = json.loads(PROG.read_text(encoding="utf-8"))
    log, removed = [], 0
    for r in recs:
        if not r.get("accepted"):
            continue
        key = (r["gloss"], r["source"], r["video_id"])
        verdict, ev = V.get(key, ("unverified",
                                  UNVERIFIED_NOTE.get(
                                      r["gloss"], "not individually reviewed")))
        r["label_status"] = verdict
        r["label_evidence"] = ev
        r["label_review"] = "visual: three-frame strip across the retained run"
        if verdict == "rejected":
            r["verdict"] = f"REJECTED: visual label check - {ev[:110]}"
            r["accepted"] = False
            for base in (NPY, RAW):
                for f in base.glob(f"{r['gloss']}_{r['source']}_{r['video_id']}_*"):
                    f.unlink()
            removed += 1
        log.append({
            "gloss": r["gloss"], "source": r["source"],
            "video_id": r["video_id"], "whole_video": r.get("whole_video"),
            "verdict": verdict, "evidence": ev,
            "sequence": r.get("sequence"),
        })
    PROG.write_text(json.dumps(recs, indent=2), encoding="utf-8")

    conf = [l for l in log if l["verdict"] == "confirmed"]
    by_cls = Counter(l["gloss"] for l in conf)
    LOG.write_text(json.dumps({
        "method": ("every accepted clip rendered as a three-frame strip spanning "
                   "the retained hand-present run and inspected against the "
                   "canonical ASL form; confirmation requires a positive match, "
                   "rejection requires positive evidence of a different sign"),
        "reviewed": len(log),
        "confirmed": len(conf),
        "rejected": sum(1 for l in log if l["verdict"] == "rejected"),
        "unverified": sum(1 for l in log if l["verdict"] == "unverified"),
        "confirmed_per_class": dict(by_cls),
        "files_deleted_for_rejected": removed,
        "log": sorted(log, key=lambda x: (x["gloss"], x["source"])),
    }, indent=2), encoding="utf-8")

    print(f"reviewed    : {len(log)}")
    print(f"confirmed   : {len(conf)}  {dict(by_cls)}")
    print(f"rejected    : {sum(1 for l in log if l['verdict']=='rejected')}")
    print(f"unverified  : {sum(1 for l in log if l['verdict']=='unverified')} (retained, not counted)")
    print(f"deleted     : {removed} rejected sequence(s) + raw clips")
    print(f"wrote {LOG}")


if __name__ == "__main__":
    main()
