#!/usr/bin/env python
"""Task 2: rebuild the acquisition priority list from current disk state.

The historical `wlasl_pilot/priority_list.json` was built from a snapshot taken
earlier in the sprint. Task 2.1 requires current counts, so this script
re-counts every class directly from the processed datasets and merges the WLASL
candidate metadata on top.

Outputs (all new, nothing overwritten):
  ml_pipeline/models/acquisition_day5/priority_day5.json
  ml_pipeline/datasets/raw/acquisition_day5/candidate_index.json
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ml_pipeline.training.day5.acquisition_core import Candidate

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
WLASL_NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot"
DAY4_NPY = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
DAY5_NPY = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
PRIORITY_LIST = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot"
                 / "priority_list.json")
ACQ_TARGETS = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot"
               / "acquisition_targets.json")
DEAD_URLS = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips"
             / "dead_urls.json")
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
CAND_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"

SPLITS = ("train", "val", "test")
DEAD_SOURCES = ("lillybauer",)   # 12/12 unavailable on Day 4


def count_msasl() -> tuple[dict, dict]:
    counts = defaultdict(lambda: {s: 0 for s in SPLITS})
    for split in SPLITS:
        d = MSASL_DIR / split
        if not d.is_dir():
            continue
        for c in d.iterdir():
            if c.is_dir():
                counts[c.name][split] = sum(1 for f in c.glob("*.npy") if f.is_file())
    return {c: dict(v) for c, v in counts.items()}, {}


def count_acquired() -> dict:
    """Sequences already acquired in the isolated Day 4 / Day 5 trees."""
    out = defaultdict(lambda: {"northtexas_day4": 0, "acquisition_day5": 0,
                               "wlasl_pilot": 0})
    for d, label in ((DAY4_NPY, "northtexas_day4"), (DAY5_NPY, "acquisition_day5"),
                     (WLASL_NPY_DIR, "wlasl_pilot")):
        if not d.is_dir():
            continue
        for f in d.rglob("*.npy"):
            out[f.name.split("_")[0].upper()][label] += 1
    return {k: dict(v) for k, v in out.items()}


def load_candidates() -> tuple[list[Candidate], list[str]]:
    """All WLASL candidates across the 100-class vocabulary."""
    dead = set()
    if DEAD_URLS.is_file():
        dead = set(json.loads(DEAD_URLS.read_text(encoding="utf-8")))
    pl = json.loads(PRIORITY_LIST.read_text(encoding="utf-8"))
    cands: list[Candidate] = []
    seen = set()
    for item in pl:
        for d in item.get("usable_details", []):
            c = Candidate(
                gloss=item["gloss"].upper(), url=d["url"],
                video_id=d["url"].rsplit("=", 1)[-1].split("&")[0],
                frame_start=int(d.get("frame_start", 0) or 0),
                frame_end=int(d.get("frame_end", 0) or 0),
                source=d.get("source", "?"), signer_id=d.get("signer_id"),
                split=d.get("split"), instance_id=d.get("instance_id"),
                origin="priority_list.json",
                msaasl_train=item.get("train", 0), msaasl_val=item.get("val", 0),
                msaasl_test=item.get("test", 0), msaasl_total=item.get("total", 0))
            if c.key in seen:
                continue
            seen.add(c.key)
            cands.append(c)
    # acquisition_targets.json holds WLASL records priority_list.json lost
    if ACQ_TARGETS.is_file():
        have = {c.gloss for c in cands}
        for t in json.loads(ACQ_TARGETS.read_text(encoding="utf-8")):
            g = t["gloss"].upper()
            if g in have:
                continue
            c = Candidate(
                gloss=g, url=t["url"],
                video_id=t["url"].rsplit("=", 1)[-1].split("&")[0],
                frame_start=int(t.get("frame_start", 0) or 0),
                frame_end=int(t.get("frame_end", 0) or 0),
                source=t.get("source", "?"), signer_id=t.get("signer_id"),
                split=t.get("split"), instance_id=t.get("instance_id"),
                origin="acquisition_targets.json")
            if c.key in seen:
                continue
            seen.add(c.key)
            cands.append(c)
    return cands, sorted(dead)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)

    counts, _ = count_msasl()
    acquired = count_acquired()
    cands, dead_msasl = load_candidates()

    by_gloss = defaultdict(list)
    for c in cands:
        by_gloss[c.gloss].append(c)

    classes = sorted(set(counts) | {c.gloss for c in cands})
    rows = []
    for g in classes:
        m = counts.get(g, {s: 0 for s in SPLITS})
        total = sum(m[s] for s in SPLITS)
        acq = acquired.get(g, {"northtexas_day4": 0, "acquisition_day5": 0,
                               "wlasl_pilot": 0})
        acq_total = sum(acq.values())
        cs = by_gloss.get(g, [])
        live = [c for c in cs if c.source not in DEAD_SOURCES]
        rows.append({
            "gloss": g,
            "train": m["train"], "val": m["val"], "test": m["test"],
            "msaasl_total": total,
            "acquired_northtexas_day4": acq["northtexas_day4"],
            "acquired_wlasl_pilot": acq["wlasl_pilot"],
            "acquired_day5": acq["acquisition_day5"],
            "acquired_total": acq_total,
            "usable_total": total + acq_total,
            "candidates_total": len(cs),
            "candidates_live_source": len(live),
            "sources": sorted({c.source for c in cs}),
            "live_sources": sorted({c.source for c in live}),
        })

    def band(r):
        if r["train"] == 0:
            return 1          # no training data at all
        if r["train"] < 5:
            return 2          # effectively untrained
        if r["train"] < 10:
            return 3          # below the Day 4 defensible floor
        if r["train"] < 15:
            return 4          # marginal
        return 5              # comfortable

    for r in rows:
        r["priority_band"] = band(r)
        # balanced coverage: scarce train data outranks abundance
        r["priority_score"] = round(1.0 / (1 + r["usable_total"]), 5)

    rows.sort(key=lambda r: (r["priority_band"], -r["priority_score"], r["gloss"]))

    payload = {
        "source_of_truth": "live filesystem counts, not a historical snapshot",
        "msasl_dir": str(MSASL_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "counts_from": sorted(counts),
        "vocabulary_size": len(classes),
        "dead_sources_excluded": list(DEAD_SOURCES),
        "dead_msasl_records": len(dead_msasl),
        "candidates_total": len(cands),
        "candidates_by_source": dict(Counter(c.source for c in cands)),
        "candidates_live": sum(1 for c in cands if c.source not in DEAD_SOURCES),
        "classes_with_candidates": len(by_gloss),
        "classes_with_live_candidates": len({c.gloss for c in cands
                                             if c.source not in DEAD_SOURCES}),
        "classes_without_any_candidate": sorted(
            set(classes) - set(by_gloss)),
        "band_definition": {
            "1": "train == 0", "2": "train < 5", "3": "train < 10",
            "4": "train < 15", "5": "train >= 15",
        },
        "rows": rows,
    }
    (OUT_DIR / "priority_day5.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    (CAND_DIR / "candidate_index.json").write_text(
        json.dumps([__import__("ml_pipeline.training.day5.acquisition_core",
                               fromlist=["candidate_to_dict"]).candidate_to_dict(c)
                    for c in cands], indent=2), encoding="utf-8")

    print(f"vocabulary size        : {len(classes)}")
    print(f"candidates total       : {len(cands)}  "
          f"(live {payload['candidates_live']})")
    print(f"candidates by source   : {payload['candidates_by_source']}")
    print(f"classes with candidates: {len(by_gloss)}")
    print(f"  live-source classes  : {payload['classes_with_live_candidates']}")
    print(f"classes with NO candidate: {len(payload['classes_without_any_candidate'])}")
    labels = {1: "train == 0", 2: "train < 5", 3: "train < 10",
              4: "train < 15", 5: "train >= 15"}
    for b in (1, 2, 3, 4, 5):
        n = sum(1 for r in rows if r["priority_band"] == b)
        print(f"band {b} ({labels[b]:<12}): {n} classes")
    print(f"\ntop 30 by priority:")
    print(f"{'CLASS':<13}{'TR':>4}{'VA':>4}{'TE':>4}{'ACQ':>5}{'USE':>5}{'LIVECAND':>9}")
    for r in rows[:30]:
        print(f"{r['gloss']:<13}{r['train']:>4}{r['val']:>4}{r['test']:>4}"
              f"{r['acquired_total']:>5}{r['usable_total']:>5}"
              f"{r['candidates_live_source']:>9}")
    print(f"\nwrote {OUT_DIR / 'priority_day5.json'}")


if __name__ == "__main__":
    main()
