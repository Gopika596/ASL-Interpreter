#!/usr/bin/env python
"""Build the restricted candidate set for the five zero-data classes.

Scope: NURSE, PLEASE, RIGHT, WATER, WHO -- the classes with zero verified
training data at the end of Day 7.

This corrects a claim in the Day 7 report. That report stated that PLEASE,
RIGHT, WATER and WHO had "zero remaining WLASL candidates" because their
source host is dead. The Day 7 feasibility module itself listed only LOST and
THANKS as having no candidates; the report mis-transcribed that. Re-querying
WLASL_v0.3.json directly shows these four classes hold 12, 12, 13 and 17 live
candidates respectively. The claim is retracted in this report.

Only records that survived host-liveness filtering are included, and the dead
sources are listed so the filtering is auditable rather than assumed.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NORM = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
        / "wlasl_normalized.json")
PROV = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
        / "PROVENANCE.json")
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "five_classes"
CANDS = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "five_classes"
         / "candidates_five.json")

TARGETS = ["NURSE", "PLEASE", "RIGHT", "WATER", "WHO"]
DEAD_HOSTS = {"aslsignbank", "handspeak", "signingsavvy", "aslpro"}
FLASH = {"aslpro"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CANDS.parent.mkdir(parents=True, exist_ok=True)
    prov = json.loads(PROV.read_text(encoding="utf-8"))
    norm = json.loads(NORM.read_text(encoding="utf-8"))

    by = defaultdict(list)
    for r in norm:
        if r["gloss_upper"] in TARGETS:
            by[r["gloss_upper"]].append(r)

    live, dead = [], []
    for g in TARGETS:
        for r in by[g]:
            if r["source"] in FLASH or r["non_http"]:
                r["drop_reason"] = "flash .swf, unplayable format"
                dead.append(r)
            elif r["source"] in DEAD_HOSTS:
                r["drop_reason"] = f"host confirmed dead ({r['source']})"
                dead.append(r)
            else:
                r["acquisition_group"] = "five"
                live.append(r)

    live.sort(key=lambda r: (r["gloss_upper"], r["source"], r["video_id"]))
    CANDS.write_text(json.dumps(live, indent=1), encoding="utf-8")

    report = {
        "targets": TARGETS,
        "wlasl_provenance": {
            "repository": prov.get("source", {}).get("repository"),
            "file": "start_kit/WLASL_v0.3.json",
            "sha256": prov.get("sha256"),
            "licence": prov.get("licence", {}).get("id"),
            "licence_note": prov.get("licence", {}).get("note"),
        },
        "retraction": {
            "day7_report_claim": ("PLEASE, RIGHT, WATER and WHO have zero remaining "
                                  "WLASL candidates because their only source host is dead"),
            "status": "RETRACTED - the claim was wrong",
            "evidence": ("the Day 7 feasibility module listed only LOST and THANKS as "
                         "having no candidates; re-querying WLASL_v0.3.json shows 12, "
                         "12, 13 and 17 live candidates for the four classes"),
        },
        "per_class": {
            g: {
                "wlasl_total": len(by[g]),
                "live_candidates": sum(1 for r in live if r["gloss_upper"] == g),
                "whole_video": sum(1 for r in live
                                   if r["gloss_upper"] == g and r["whole_video"]),
                "frame_ranged": sum(1 for r in live
                                    if r["gloss_upper"] == g and not r["whole_video"]),
                "sources": dict(Counter(r["source"] for r in live
                                        if r["gloss_upper"] == g).most_common()),
            } for g in TARGETS
        },
        "excluded": {
            "count": len(dead),
            "by_reason": dict(Counter(r["drop_reason"].split("(")[0].strip()
                                      for r in dead).most_common()),
            "detail": [{"gloss": r["gloss_upper"], "source": r["source"],
                        "url": r["url"], "reason": r["drop_reason"]} for r in dead],
        },
        "live_candidate_total": len(live),
    }
    (OUT_DIR / "candidate_inventory_five.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    print(f"{'CLASS':<9}{'WLASL':>6}{'LIVE':>6}{'WHOLE':>6}{'FRAMED':>8}  SOURCES")
    for g in TARGETS:
        c = report["per_class"][g]
        print(f"{g:<9}{c['wlasl_total']:>6}{c['live_candidates']:>6}"
              f"{c['whole_video']:>6}{c['frame_ranged']:>8}  "
              f"{','.join(c['sources'])}")
    print(f"\nlive candidates total : {len(live)}")
    print(f"excluded              : {len(dead)}  {report['excluded']['by_reason']}")
    print(f"wrote {CANDS}")


if __name__ == "__main__":
    main()
