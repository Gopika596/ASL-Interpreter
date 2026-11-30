#!/usr/bin/env python
"""Task 2: build the expanded 100-class candidate inventory from WLASL_v0.3.json.

Dedup is by ACTUAL VIDEO IDENTITY plus temporal overlap, never by URL string or
signer id:
  * signer_id is namespaced per corpus and collides (MS-ASL 9 != WLASL 9);
  * the same video is reachable under several URL spellings (youtube.com/watch
    vs youtu.be, http vs https);
  * one video frequently carries several glosses, and one gloss can occupy
    several non-overlapping windows of the same video.
Two records are the same piece of video iff their video_id matches AND their
time windows overlap or either is the whole video.

Every record keeps source id, url, frame bounds, gloss, wlasl split, video id,
signer, licence pointer and provenance.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NORM = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
        / "wlasl_normalized.json")
RECON = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
         / "wlasl_reconciliation.json")
LIVENESS = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
            / "source_liveness.json")
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
INVENTORY = OUT_DIR / "candidate_inventory_day6.json"
PROV = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
        / "PROVENANCE.json")

# Sources whose hosts are confirmed unreachable as of Day 6.
DEAD_HOSTS = {"aslsignbank", "handspeak", "signingsavvy"}
# YouTube-backed sources: the host being up says nothing about a specific video.
YOUTUBE_SOURCES = {"asl5200", "aslu", "asllex", "lillybauer", "northtexas",
                   "scott", "valencia-asl"}
FLASH = {"aslpro"}


def canonical_url(u: str) -> str:
    u = u.split("&")[0]
    if "youtube.com/watch" in u:
        return "yt:" + u.rsplit("=", 1)[-1]
    if "youtu.be/" in u:
        return "yt:" + u.rsplit("/", 1)[-1]
    return u.rstrip("/").lower()


def windows_overlap(a, b) -> bool:
    """True when two annotated windows in one video denote the same footage."""
    a_whole, b_whole = a["whole_video"], b["whole_video"]
    if a_whole or b_whole:
        return False if (a_whole and b_whole) else True
    lo = max(a["frame_start"] or 0, b["frame_start"] or 0)
    hi = min((a["frame_end"] if a["frame_end"] != -1 else a["frame_start"] + 1e9),
             (b["frame_end"] if b["frame_end"] != -1 else b["frame_start"] + 1e9))
    return hi >= lo


def main():
    rows = json.loads(NORM.read_text(encoding="utf-8"))
    recon = json.loads(RECON.read_text(encoding="utf-8"))
    live = json.loads(LIVENESS.read_text(encoding="utf-8"))
    prov = json.loads(PROV.read_text(encoding="utf-8"))

    on_disk = set()
    for split in ("train", "val", "test"):
        d = MSASL_DIR / split
        if d.is_dir():
            on_disk |= {c.name for c in d.iterdir() if c.is_dir()}

    lic = prov.get("licence", {})
    cands, dropped = [], Counter()
    for r in rows:
        g = r["gloss_upper"]
        if g not in on_disk:
            dropped["gloss outside project vocabulary"] += 1
            continue
        if r["source"] in FLASH or r["non_http"]:
            dropped["flash .swf, unplayable format"] += 1
            continue
        if r["source"] in DEAD_HOSTS:
            dropped[f"host dead ({r['source']})"] += 1
            continue
        cands.append(r)

    # ---- dedup by video identity + temporal overlap ----------------------- #
    by_video = defaultdict(list)
    for r in cands:
        key = r["video_id"] or canonical_url(r["url"])
        by_video[key].append(r)

    unique, merged = [], 0
    for key, group in by_video.items():
        group.sort(key=lambda r: (r["frame_start"] if r["frame_start"] is not None
                                  else 0))
        kept: list[dict] = []
        for r in group:
            hit = next((k for k in kept
                        if windows_overlap(k, r)
                        and k["gloss_upper"] == r["gloss_upper"]), None)
            if hit is not None:
                merged += 1
                hit.setdefault("duplicate_records", []).append(
                    {"url": r["url"], "instance_id": r["instance_id"],
                     "frame_start": r["frame_start"], "frame_end": r["frame_end"]})
                continue
            r = dict(r)
            r["canonical_url"] = canonical_url(r["url"])
            r["provenance"] = {
                "dataset": "WLASL v0.3",
                "repository": prov.get("source", {}).get("repository"),
                "file": "start_kit/WLASL_v0.3.json",
                "sha256": prov.get("sha256"),
                "licence": lic.get("id"),
                "licence_note": lic.get("note"),
                "wlasl_split": r["split_wlasl"],
            }
            kept.append(r)
        unique.extend(kept)

    # ---- per-class rollup -------------------------------------------------- #
    per_class = defaultdict(lambda: {
        "instances": 0, "by_source": Counter(), "whole_video": 0,
        "framed": 0, "wlasl_split": Counter(), "signers": set(), "videos": set()})
    for r in unique:
        e = per_class[r["gloss_upper"]]
        e["instances"] += 1
        e["by_source"][r["source"]] += 1
        e["whole_video" if r["whole_video"] else "framed"] += 1
        e["wlasl_split"][r["split_wlasl"]] += 1
        if r["signer_id"] is not None:
            e["signers"].add(r["signer_id"])
        e["videos"].add(r["video_id"] or canonical_url(r["url"]))

    msaasl = {}
    for split in ("train", "val", "test"):
        d = MSASL_DIR / split
        if d.is_dir():
            for c in d.iterdir():
                if c.is_dir():
                    msaasl[c.name] = {s: sum(1 for f in c.glob("*.npy"))
                                      for s in (["train", "val", "test"])} \
                        if False else {s: sum(1 for f in c.glob("*.npy"))
                                       for s in ("train", "val", "test")}

    classes = []
    for g in sorted(on_disk):
        e = per_class.get(g, {"instances": 0, "by_source": Counter(),
                              "whole_video": 0, "framed": 0,
                              "wlasl_split": Counter(), "signers": set(),
                              "videos": set()})
        m = msaasl.get(g, {"train": 0, "val": 0, "test": 0})
        total = sum(m.values())
        if e["instances"] == 0:
            status = "no WLASL record"
        elif e["whole_video"] > 0:
            status = "usable (whole-video, no frame-boundary risk)"
        elif e["framed"] > 0:
            status = "usable (frame-ranged; needs boundary verification)"
        else:
            status = "unknown"
        classes.append({
            "gloss": g,
            "msasl_train": m["train"], "msasl_val": m["val"],
            "msasl_test": m["test"], "msasl_total": total,
            "wlasl_instances": e["instances"],
            "wlasl_videos": len(e["videos"]),
            "wlasl_signers": len(e["signers"]),
            "whole_video": e["whole_video"], "framed": e["framed"],
            "by_source": dict(e["by_source"].most_common()),
            "wlasl_split": dict(e["wlasl_split"]),
            "status": status,
            "eligible_before_acquisition": (m["train"] >= 10 and m["val"] >= 1
                                            and m["test"] >= 1),
        })

    payload = {
        "built_from": {
            "wlasl": str(NORM.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": prov.get("sha256"),
            "glosses_in_wlasl": recon["metadata"]["glosses"],
            "instances_in_wlasl": recon["metadata"]["instances_total"],
            "instances_for_100_classes": recon["reconciliation"][
                "recovered_instances_for_100_classes"],
        },
        "licence": lic,
        "dedup_rule": {
            "key": "video_id when present, else canonical URL (host+path, yt ids unified)",
            "merge": ("two records are the same footage when their video identity "
                      "matches AND their time windows overlap (or either is the "
                      "whole video) AND their gloss matches"),
            "never_keyed_on": ["signer_id", "raw URL string"],
        },
        "filtering": {
            "glosses_outside_vocabulary": dropped["gloss outside project vocabulary"],
            "flash_unplayable": dropped["flash .swf, unplayable format"],
            "host_dead": sum(v for k, v in dropped.items() if k.startswith("host dead")),
            "host_dead_detail": {k: v for k, v in dropped.items()
                                 if k.startswith("host dead")},
            "kept": len(unique),
        },
        "totals": {
            "classes": len(classes),
            "classes_with_candidates": sum(1 for c in classes
                                           if c["wlasl_instances"] > 0),
            "classes_with_no_wlasl_record": [c["gloss"] for c in classes
                                             if c["wlasl_instances"] == 0],
            "candidate_instances": sum(c["wlasl_instances"] for c in classes),
            "whole_video": sum(c["whole_video"] for c in classes),
            "framed": sum(c["framed"] for c in classes),
            "records_merged_by_dedup": merged,
            "duplicate_records_available_before": recon["reconciliation"][
                "priority_list_usable_details_records"],
        },
        "youtube_caution": {
            "sources": sorted(YOUTUBE_SOURCES & {c for c in
                                                 {r['source'] for r in unique}}),
            "note": ("Host liveness is not video liveness for these. Days 4-5 found "
                     "every lillybauer URL unavailable even though the host resolves. "
                     "Availability must be established per video during acquisition."),
        },
        "classes": classes,
    }
    INVENTORY.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    t = payload["totals"]
    print(f"candidate instances for 100 classes : {t['candidate_instances']}")
    print(f"  whole-video (no boundary risk)   : {t['whole_video']}")
    print(f"  frame-ranged (boundary risk)     : {t['framed']}")
    print(f"  duplicate records merged         : {t['records_merged_by_dedup']}")
    print(f"  records available before Day 6   : {t['duplicate_records_available_before']}")
    print(f"classes with candidates            : {t['classes_with_candidates']}")
    print(f"classes with NO WLASL record       : {t['classes_with_no_wlasl_record']}")
    print(f"\nexpansion vs Day 5: {t['candidate_instances']} usable candidates "
          f"vs 70 live before")
    print(f"\n{'CLASS':<13}{'MSASL':>7}{'WLASL':>7}{'VIDS':>6}{'WHOLE':>7}{'FRAMED':>8}  STATUS")
    for c in classes:
        print(f"{c['gloss']:<13}{c['msasl_total']:>7}{c['wlasl_instances']:>7}"
              f"{c['wlasl_videos']:>6}{c['whole_video']:>7}{c['framed']:>8}  "
              f"{c['status'][:46]}")
    print(f"\nwrote {INVENTORY}")


if __name__ == "__main__":
    main()
