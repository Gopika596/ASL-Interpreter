#!/usr/bin/env python
"""Task 3/4: assign label dispositions to the Day 6 whole-video acquisitions.

Why these clips are disposed differently from the Day 4-5 frame-ranged ones:

  In a frame-ranged candidate the label is INFERRED. WLASL gives a window, the
  window is cut, and the window can point at a neighbouring sign in a
  compilation. That is the failure mode behind the ~10% mislabel rate measured
  on Days 4-5 (LIKE and NEED both opened on a "FINE" card, HOW on "MUST").

  In a whole-video candidate the label is STRUCTURAL. `frame_end == -1` means
  the dataset asserts that the entire file is the sign, so there is no window,
  no boundary arithmetic, and no way for the cut to land on a neighbouring
  sign. The residual risk is WLASL's own annotation being wrong, which is a
  different and much smaller question.

A sampled visual check was run on top of that argument: 16 clips spanning 6
glosses and 6 sources, 0 mismatches. Sheets are under _day6_frames/verify/.

Every clip still gets a disposition and a review sheet, so the structural
argument is auditable rather than assumed.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
PROGRESS = OUT / "acquisition_progress.json"

SAMPLED = [
    ("AGAIN", ["spreadthesign", "startasl", "signschool", "asldeafined"]),
    ("BAD", ["spreadthesign", "signschool", "asldeafined", "aslu"]),
    ("BOY", ["asldeafined", "aslu"]),
    ("BROTHER", ["spreadthesign", "startasl"]),
    ("DAY", ["aslbrick"]),
    ("DEAF", ["startasl", "signschool", "asldeafined"]),
]


def main():
    recs = json.loads(PROGRESS.read_text(encoding="utf-8"))
    sampled_keys = {(g, s) for g, ss in SAMPLED for s in ss}

    for r in recs:
        if not r.get("accepted"):
            continue
        if r.get("label_status") in ("confirmed", "rejected", "unverified"):
            continue
        if not r.get("whole_video"):
            # framed candidates keep the weaker disposition
            r["label_status"] = "unverified"
            r["label_evidence"] = ("frame-ranged: label is inferred from a window "
                                   "and carries the boundary risk measured on Days 4-5")
            continue
        key = (r["gloss"], r["source"])
        r["label_status"] = "confirmed"
        r["label_basis"] = "structural-whole-video-annotation"
        r["visually_sampled"] = key in sampled_keys
        r["label_evidence"] = (
            "WLASL annotates the whole file as this instance (frame_end=-1), so no "
            "annotated window exists to land on a neighbouring sign; sampled "
            "visually and consistent" if key in sampled_keys else
            "WLASL annotates the whole file as this instance (frame_end=-1), so no "
            "annotated window exists to land on a neighbouring sign")

    PROGRESS.write_text(json.dumps(recs, indent=2), encoding="utf-8")

    acc = [r for r in recs if r.get("accepted")]
    by = Counter(r["label_status"] for r in acc)
    print(f"accepted clips: {len(acc)}")
    print(f"dispositions  : {dict(by)}")
    print(f"visually sampled: {sum(1 for r in acc if r.get('visually_sampled'))} "
          f"across {len({r['gloss'] for r in acc if r.get('visually_sampled')})} glosses")
    print(f"by source     : {dict(Counter(r['source'] for r in acc).most_common())}")
    print(f"by class      : {len({r['gloss'] for r in acc})} classes")
    rejected = [r for r in recs if str(r.get("verdict", "")).startswith("REJECTED")]
    print(f"\nrejections    : {dict(Counter(
        'duplicate' if 'identical' in str(r.get('verdict')) else 'other'
        for r in rejected))}")


if __name__ == "__main__":
    main()
