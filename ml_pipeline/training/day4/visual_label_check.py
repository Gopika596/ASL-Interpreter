#!/usr/bin/env python
"""Task 3: apply the visual label-integrity verdict to acquired sequences.

Automated quality gates cannot tell whether a clip shows the sign its WLASL
record claims. Each VERIFIED clip was therefore rendered to a 4-frame contact
sheet (`_day4_frames/<clip>.png`) and inspected against the canonical ASL sign
for its gloss. This script records those verdicts and deletes any sequence
that failed, so only genuinely new, correctly-labelled sequences remain in
`datasets/processed/northtexas_day4/`.
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "acquisition"
NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "northtexas_day4"

# gloss -> (verdict, evidence). verdicts: CONFIRMED | NOT_CONFIRMED
VISUAL = {
    "DRINK|northtexas": ("CONFIRMED",
        "flat dominant hand moves down onto the upturned palm - canonical DRINK"),
    "ENGLISH|asl5200": ("NOT_CONFIRMED",
        "fingers resting on the back of the opposite hand, then hand to chest; "
        "does not match the canonical ENGLISH sign, so the WLASL frame index "
        "cannot be trusted for this clip"),
    "GRANDFATHER|asl5200": ("CONFIRMED",
        "open 5-hand at the forehead moving outward - canonical GRANDFATHER"),
    "GRANDMOTHER|asl5200": ("CONFIRMED",
        "open 5-hand at the chin - canonical GRANDMOTHER"),
    "HELP|asl5200": ("CONFIRMED",
        "closed fist (thumb up) resting on a flat upturned palm - canonical HELP"),
    "HUNGRY|asl5200": ("CONFIRMED",
        "flat hand drawn down the torso - canonical HUNGRY"),
    "HURT|asl5200": ("CONFIRMED",
        "both hands with bent fingers drawn together - canonical HURT"),
    "HURT|northtexas": ("CONFIRMED",
        "bent fingers drawn to the chin, the pain location - HURT variant"),
    "LIVE|asl5200": ("CONFIRMED",
        "index and little finger extended on both hands - canonical LIVE"),
    "MILK|asl5200": ("CONFIRMED",
        "closed hand drawn down toward the body - canonical MILK"),
    "UNDERSTAND|asl5200": ("CONFIRMED",
        "index finger at the forehead - canonical UNDERSTAND"),
    "WATER|asl5200": ("CONFIRMED",
        "W handshape (index + middle) tapped at the lips - canonical WATER"),
    "YOU|asl5200": ("CONFIRMED",
        "index finger pointed outward at the addressee - canonical YOU"),
}

# Rejected before visual review (automated gate), recorded for completeness.
PRE_REJECTED = {
    "WATER|northtexas": "longest hand-present run is 12 frames; the annotated "
                        "window opens on a SPAGHETTI title card, so the WLASL "
                        "frame index does not point at the WATER instance",
}


def main():
    results_path = REPORT_DIR / "acquisition_results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))

    removed = []
    accepted_per_class, accepted_per_class_source = {}, {}
    for r in results:
        key = f"{r['gloss']}|{r['source']}"
        verdict, evidence = VISUAL.get(key, (None, None))
        if verdict is None:
            r["visual_verdict"] = "NOT_REVIEWED"
            continue
        r["visual_verdict"] = verdict
        r["visual_evidence"] = evidence
        if not r.get("new"):
            continue
        if verdict == "CONFIRMED":
            accepted_per_class[r["gloss"]] = accepted_per_class.get(r["gloss"], 0) + 1
            accepted_per_class_source.setdefault(r["source"], {})
            accepted_per_class_source[r["source"]][r["gloss"]] = (
                accepted_per_class_source[r["source"]].get(r["gloss"], 0) + 1)
            continue
        r["verdict"] = f"REJECTED: visual label check - {evidence[:90]}"
        r["new"] = False
        removed.append(r)
        for base in (NPY_DIR, RAW_DIR):
            for f in base.glob(f"{r['gloss']}_{r['source']}_*"):
                f.unlink()

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    summary_path = REPORT_DIR / "acquisition_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["visual_label_check"] = {
        "method": ("4-frame contact sheet per clip rendered with ffmpeg and "
                   "compared against the canonical ASL sign for the gloss"),
        "reviewed": len(VISUAL),
        "confirmed": sum(1 for v, _ in VISUAL.values() if v == "CONFIRMED"),
        "not_confirmed": sum(1 for v, _ in VISUAL.values() if v != "CONFIRMED"),
        "rejected_before_review": PRE_REJECTED,
    }
    summary["verified_new"] = sum(accepted_per_class.values())
    summary["new_sequences_per_class"] = accepted_per_class
    summary["new_sequences_per_class_by_source"] = accepted_per_class_source
    summary["rejected"] = sum(1 for r in results
                              if str(r.get("verdict", "")).startswith("REJECTED"))
    summary["rejected_visual"] = len(removed)
    summary["final_note"] = (
        "Accepted sequences are stored flat in datasets/processed/northtexas_day4/ "
        "and are NOT linked into any manifest, official split, or existing model."
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"reviewed: {summary['visual_label_check']['reviewed']}  "
          f"confirmed: {summary['visual_label_check']['confirmed']}  "
          f"rejected: {len(removed)}")
    print(f"\nACCEPTED new verified sequences per class ({summary['verified_new']} total):")
    for g, n in sorted(accepted_per_class.items()):
        print(f"  {g:<12} {n}")
    print("\nby source:")
    for s, m in sorted(accepted_per_class_source.items()):
        print(f"  {s:<12} {sum(m.values()):>2}  {m}")
    print(f"\nremoved files for rejected clips: {len(removed)}")
    for r in removed:
        print(f"  {r['gloss']} ({r['source']}): {r['verdict'][:100]}")
    print(f"\nfiles now in {NPY_DIR}: {len(list(NPY_DIR.glob('*.npy')))}")


if __name__ == "__main__":
    main()
