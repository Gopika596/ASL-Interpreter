#!/usr/bin/env python
"""Task 1/2: normalise WLASL_v0.3.json and map it onto the 100 target classes.

The upstream file is never modified. This module writes a normalized COPY for
analysis, then reconciles the Day 5 "1,721 instances" figure against what the
recovered metadata actually contains.

Reconciliation questions answered here:
  * How many instances does WLASL hold in total, and for our 100 classes?
  * How many of the 1,721 figure are actually candidates, and why did the old
    pipeline only see 131?
  * Which sources exist, which are downloadable, which are dead?
  * Does WLASL's own split assignment conflict with anything we hold?
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WLASL = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
         / "WLASL_v0.3.json")
PROV = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
        / "PROVENANCE.json")
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
PRIORITY_LIST = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot"
                 / "priority_list.json")
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
NORMALIZED = OUT_DIR / "wlasl_normalized.json"
RECON = OUT_DIR / "wlasl_reconciliation.json"

# Sources observed dead in this project (Day 4/5 acquisition logs).
DEAD_SOURCES = {"lillybauer"}
# Sources whose URLs are non-HTTP or otherwise not directly downloadable.
NON_HTTP = {"swf"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(WLASL.read_text(encoding="utf-8"))
    prov = json.loads(PROV.read_text(encoding="utf-8")) if PROV.is_file() else {}

    # ---- normalized copy (the original stays byte-exact) ------------------- #
    norm = []
    for entry in data:
        g = entry["gloss"]
        for inst in entry.get("instances", []):
            url = inst.get("url", "")
            vid = inst.get("video_id")
            norm.append({
                "gloss": g,
                "gloss_upper": g.upper(),
                "url": url,
                "url_host": (url.split("/")[2] if "//" in url else ""),
                "video_id": str(vid) if vid is not None else None,
                "signer_id": inst.get("signer_id"),
                "source": inst.get("source"),
                "split_wlasl": inst.get("split"),
                "frame_start": inst.get("frame_start"),
                "frame_end": inst.get("frame_end"),
                "fps": inst.get("fps"),
                "instance_id": inst.get("instance_id"),
                "variation_id": inst.get("variation_id"),
                "bbox": inst.get("bbox"),
                "whole_video": inst.get("frame_end") == -1,
                "dead_source": inst.get("source") in DEAD_SOURCES,
                "non_http": any(url.lower().endswith(s) for s in NON_HTTP),
            })
    NORMALIZED.write_text(json.dumps(norm, indent=1), encoding="utf-8")

    # ---- vocabulary mapping ------------------------------------------------ #
    on_disk = set()
    for split in ("train", "val", "test"):
        d = MSASL_DIR / split
        if d.is_dir():
            on_disk |= {c.name for c in d.iterdir() if c.is_dir()}
    pl = json.loads(PRIORITY_LIST.read_text(encoding="utf-8"))
    pl_counts = {p["gloss"].upper(): p for p in pl}

    by_gloss = defaultdict(list)
    for r in norm:
        by_gloss[r["gloss_upper"]].append(r)

    # ---- reconcile the 1721 figure ---------------------------------------- #
    old_total = sum(p.get("wlasl_instances", 0) for p in pl)
    old_usable = sum(p.get("usable_instances", 0) for p in pl)
    old_usable_details = sum(len(p.get("usable_details", [])) for p in pl)
    new_for_100 = sum(len(by_gloss.get(c, [])) for c in on_disk)
    new_exact = sum(len(v) for k, v in by_gloss.items() if k in on_disk)

    # Where did instances go? Map old per-class counts to the recovered data.
    mismatches = []
    for c in sorted(on_disk):
        old = pl_counts.get(c, {}).get("wlasl_instances", 0)
        new = len(by_gloss.get(c, []))
        if old != new:
            mismatches.append({"gloss": c, "priority_list": old, "wlasl_v0.3": new,
                               "delta": new - old})
    glosses_in_pl_not_in_wlasl = [c for c in pl_counts if c not in by_gloss]
    glosses_in_wlasl_not_in_pl = [c for c in by_gloss if c not in pl_counts]
    missing_100 = sorted(on_disk - set(by_gloss))

    # ---- source census ----------------------------------------------------- #
    src_all = Counter(r["source"] for r in norm)
    src_100 = Counter(r["source"] for r in norm if r["gloss_upper"] in on_disk)
    src_100_live = Counter(r["source"] for r in norm
                           if r["gloss_upper"] in on_disk
                           and r["source"] not in DEAD_SOURCES
                           and not r["non_http"])

    downloadability = {}
    for s in src_all:
        rows = [r for r in norm if r["source"] == s]
        downloadability[s] = {
            "instances_total": len(rows),
            "instances_in_100_classes": sum(1 for r in rows
                                            if r["gloss_upper"] in on_disk),
            "hosts": dict(Counter(r["url_host"] for r in rows).most_common(3)),
            "youtube_share": round(sum(1 for r in rows
                                       if "youtube" in r["url_host"]
                                       or "youtu.be" in r["url_host"]) / len(rows), 3),
            "whole_video_share": round(sum(1 for r in rows if r["whole_video"])
                                       / len(rows), 3),
            "median_fps": sorted(Counter(r["fps"] for r in rows).items(),
                                 key=lambda kv: -kv[1])[:3],
            "status": ("dead (confirmed unavailable)" if s in DEAD_SOURCES
                       else "not directly downloadable (flash)"
                       if all(r["non_http"] for r in rows) else "candidate"),
        }

    # ---- split field: does WLASL's own split matter? ---------------------- #
    wlasl_splits = Counter(r["split_wlasl"] for r in norm if r["gloss_upper"] in on_disk)

    recon = {
        "metadata": {
            "path": str(WLASL.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "bytes": prov.get("bytes"),
            "sha256": prov.get("sha256"),
            "glosses": len(data),
            "instances_total": len(norm),
            "schema": {
                "top_level": "list of {gloss, instances[]}",
                "instance_fields": sorted(data[0]["instances"][0].keys()),
                "notes": {
                    "video_id": ("stable per-video identifier; required to dedupe by "
                                 "actual video identity rather than URL string"),
                    "fps": "declared frame rate per instance (mostly 25, not 30)",
                    "frame_end": "-1 means the whole video is the sign",
                    "split": ("WLASL publishes its OWN train/val/test assignment; "
                              "this is a documented split design owned by the "
                              "dataset, distinct from the official MS-ASL splits "
                              "used for our models"),
                    "bbox": "signer bounding box in the source video",
                    "variation_id": "distinct rendering of the same sign",
                },
            },
            "licence": prov.get("licence"),
        },
        "reconciliation": {
            "priority_list_glosses": len(pl_counts),
            "project_vocabulary": len(on_disk),
            "priority_list_wlasl_instances_sum": old_total,
            "priority_list_usable_instances_sum": old_usable,
            "priority_list_usable_details_records": old_usable_details,
            "recovered_instances_for_100_classes": new_for_100,
            "recovered_glosses_matching_100_classes": len(
                {k for k in by_gloss if k in on_disk}),
            "recovered_glosses_matching_exactly": new_exact,
            "per_class_mismatches": len(mismatches),
            "mismatch_examples": mismatches[:15],
            "classes_in_100_with_no_wlasl_record": missing_100,
            "glosses_in_priority_list_absent_from_wlasl": glosses_in_pl_not_in_wlasl[:20],
            "glosses_in_wlasl_absent_from_priority_list": len(glosses_in_wlasl_not_in_pl),
            "verdict": (
                f"The 1,721 figure is the sum of the OLD per-class counts. The "
                f"recovered metadata yields {new_for_100} instances for the same 100 "
                f"classes, so the old list was not a random sample of WLASL but a "
                f"heavily pre-filtered subset. It also carried only "
                f"{old_usable_details} concrete (url, frame range) records, which is "
                f"what every previous day was limited to."),
        },
        "source_census_all_2000_glosses": dict(src_all.most_common()),
        "source_census_100_classes": dict(src_100.most_common()),
        "source_census_100_classes_live": dict(src_100_live.most_common()),
        "downloadability": downloadability,
        "wlasl_own_split_distribution_100_classes": dict(wlasl_splits),
        "normalized_copy": str(NORMALIZED.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    RECON.write_text(json.dumps(recon, indent=2), encoding="utf-8")

    print(f"recovered metadata : {len(data)} glosses, {len(norm)} instances")
    print(f"instances for our 100 classes : {new_for_100}")
    print(f"priority_list claimed        : {old_total}")
    print(f"concrete (url,frames) records available before : {old_usable_details}")
    print(f"classes with no WLASL record : {len(missing_100)} {missing_100}")
    print(f"per-class count mismatches   : {len(mismatches)}")
    for m in mismatches[:8]:
        print(f"   {m['gloss']:<12} old={m['priority_list']:<4} new={m['wlasl_v0.3']:<4} "
              f"delta={m['delta']:+}")
    print(f"\nsources across 2000 glosses : {len(src_all)}")
    print(f"sources within 100 classes   : {len(src_100)}")
    print(f"live sources within 100      : {len(src_100_live)}")
    for s, n in src_100_live.most_common(12):
        d = downloadability[s]
        print(f"   {s:<18}{n:>5}  yt={d['youtube_share']:.2f} whole_vid={d['whole_video_share']:.2f} "
              f"fps={d['median_fps'][:2]}")
    print(f"\nWLASL own splits (100 classes): {dict(wlasl_splits)}")
    print(f"wrote {RECON}")


if __name__ == "__main__":
    main()
