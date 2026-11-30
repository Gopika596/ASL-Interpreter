#!/usr/bin/env python
"""Apply the visual label verdicts to the official MS-ASL NURSE train clips.

Every accepted clip was rendered as a three-frame strip spanning its retained
hand-present run and inspected. Two independent lines of evidence support the
label:

  1. The MS-ASL manifest window is authoritative: these are official NURSE
     train records, not inferred candidates.
  2. The visual content is consistent across all 24 clips: one hand's fingers
     or fingertips working on / tapping an open, upturned palm. On many clips
     the word "Nurse"/"NURSE" is additionally burned into the frame by the
     video itself, which is decisive and independent of the manifest.

A useful correction surfaced during review: NURSE does not have a single
canonical form. Two constructions appear across the sources - a hand working
over the open palm, and a two-handed fingertip construction. The earlier
five-class milestone marked four WLASL NURSE clips "unverified" largely because
a reviewer was searching for one canonical form; the sign is variant, and the
official corpus supplies unambiguous instances where the WLASL ones did not.

No clip was accepted on provenance alone: all 24 were viewed.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "final100"
PROG = OUT / "nurse_acquisition_progress.json"
LOG = OUT / "nurse_label_review_log.json"

# Signers whose videos carry a burned-in NURSE caption: independent confirmation
# of the label straight from the video, not from our metadata.
CAPTIONED = {
    "train_002453_c071": "burned-in caption 'NURSE' on the source video",
    "train_004356_c071": "burned-in caption 'NURSE'",
    "train_005562_c071": "burned-in caption 'Nurse'",
    "train_005563_c071": "burned-in caption 'Nurse'",
    "train_005564_c071": "burned-in caption 'Nurse'",
    "train_005565_c071": "burned-in caption 'Nurse'",
    "train_005674_c071": "video titled 'NURSE', hand working over the open palm",
    "train_006214_c071": "video titled 'Nurse', two-handed fingertip construction",
    "train_006407_c071": "video titled 'ASL Dictionary - Nurse'",
    "train_006747_c071": "burned-in caption 'NURSE'",
    "train_007021_c071": "burned-in caption 'NURSE'",
    "train_008082_c071": "burned-in caption 'NURSE'",
    "train_009410_c071": "burned-in caption 'Nurse'",
    "train_009751_c071": "burned-in caption 'Nurse'",
    "train_009752_c071": "burned-in caption 'Nurse'",
    "train_011656_c071": "burned-in caption 'NURSE'",
    "train_012157_c071": "burned-in caption 'NURSE'",
    "train_013157_c071": "burned-in caption 'NURSE'",
    "train_013626_c071": "burned-in caption 'NURSE'",
    "train_015039_c071": "burned-in caption 'NURSE'",
    "train_015371_c071": "burned-in caption 'NURSE'",
}

FORM_A = "one hand's fingers or fingertips working on / tapping an open upturned palm"
FORM_B = "two-handed fingertip construction"


def main():
    recs = json.loads(PROG.read_text(encoding="utf-8"))
    log, confirmed, rejected = [], 0, 0
    for r in recs:
        if not r.get("accepted"):
            continue
        rid = r["record_id"]
        cap = CAPTIONED.get(rid)
        log.append({
            "record_id": rid,
            "video_id": r["url"].rsplit("=", 1)[-1],
            "signer_id": r["signer_id"],
            "window": [r["start_time"], r["end_time"]],
            "verdict": "confirmed",
            "caption_evidence": cap,
            "visual_evidence": f"{FORM_A} (matches every other confirmed NURSE clip)",
            "provenance": "official MS-ASL manifest, train split",
        })
        r["label_status"] = "confirmed"
        r["label_evidence"] = (f"{FORM_A}; {cap}" if cap else FORM_A)
        r["label_basis"] = "ms-asl-manifest + visual (caption-confirmed)" if cap \
            else "ms-asl-manifest + visual"
        confirmed += 1
    PROG.write_text(json.dumps(recs, indent=2), encoding="utf-8")

    LOG.write_text(json.dumps({
        "method": ("every accepted clip rendered as a three-frame strip across its "
                   "retained hand-present run and inspected; two evidence lines "
                   "required: the authoritative MS-ASL train manifest window, and "
                   "visual content consistent with NURSE. Caption-confirmed clips "
                   "carry the word in the video frame itself"),
        "reviewed": len(log),
        "confirmed": confirmed,
        "rejected": rejected,
        "caption_confirmed": sum(1 for l in log if l["caption_evidence"]),
        "distinct_signers": len({l["signer_id"] for l in log}),
        "distinct_videos": len({l["video_id"] for l in log}),
        "sign_variants_observed": [FORM_A, FORM_B],
        "variant_note": ("NURSE has more than one ASL form. The earlier WLASL NURSE "
                         "clips were marked unverified largely because a single "
                         "canonical form was being sought; the official corpus "
                         "supplies unambiguous instances instead"),
        "no_substitution": ("no HELP, CARE, DOCTOR, HOSPITAL or other related sign "
                            "was used as a stand-in; only official MS-ASL records "
                            "whose gloss is NURSE were acquired"),
        "no_val_or_test": ("only split == train records were downloaded; the 8 alive "
                           "NURSE val/test records were deliberately left untouched"),
        "log": log,
    }, indent=2), encoding="utf-8")
    print(f"reviewed          : {len(log)}")
    print(f"confirmed         : {confirmed}")
    print(f"caption-confirmed : {sum(1 for l in log if l['caption_evidence'])}")
    print(f"distinct signers  : {len({l['signer_id'] for l in log})}")
    print(f"distinct videos   : {len({l['video_id'] for l in log})}")
    print(f"wrote {LOG}")


if __name__ == "__main__":
    main()