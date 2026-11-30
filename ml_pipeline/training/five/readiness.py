#!/usr/bin/env python
"""Task 5: training-readiness audit after the five-class recovery.

Recalculates coverage for all 100 classes from live disk state, builds the
complete 100-class label mapping, and decides whether the data supports a
100-class training run. No model is trained.

Rule, unchanged since Day 4:
    a class is TRAINABLE if it has >=1 verified training example
    a class is DEFENSIBLE if it has >=10 verified training examples and at
                          least one independent val and one independent test
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MSASL = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
FIVE = ROOT / "ml_pipeline" / "datasets" / "processed" / "five_classes"
D5 = ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
D6 = ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6"
D4RES = ROOT / "ml_pipeline" / "models" / "exp_24" / "acquisition" / "acquisition_results.json"
D5P = ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
D5V = ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "label_verdicts.json"
D6P = ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "acquisition_progress.json"
D6V = ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "review24_verdicts.json"
FIVEP = ROOT / "ml_pipeline" / "models" / "five_classes" / "acquisition_progress.json"
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
OUT = ROOT / "ml_pipeline" / "models" / "five_classes"
SPLITS = ("train", "val", "test")
MIN_TRAIN, MIN_VAL, MIN_TEST = 10, 1, 1
TARGETS = ["NURSE", "PLEASE", "RIGHT", "WATER", "WHO"]


def load(p, d):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else d
    except json.JSONDecodeError:
        return d


def sha(p):
    return hashlib.sha1(p.read_bytes()).hexdigest()


def main():
    counts = {}
    for s in SPLITS:
        d = MSASL / s
        if d.is_dir():
            for c in d.iterdir():
                if c.is_dir():
                    counts.setdefault(c.name, {x: 0 for x in SPLITS})[s] = \
                        sum(1 for f in c.glob("*.npy") if f.is_file())

    # confirmed auxiliary, per source tree
    aux = {}

    def add(gloss, item):
        aux.setdefault(gloss, []).append(item)

    for r in load(D4RES, []):
        if r.get("visual_verdict") == "confirmed" and r.get("new"):
            add(r["gloss"], {"sprint": "day4", "source": r["source"],
                             "video_id": r["url"].rsplit("=", 1)[-1],
                             "label_basis": "visual-confirmed"})
    d5v = load(D5V, {})
    for r in load(D5P, []):
        k = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        st = d5v.get(k, {}).get("verdict", r.get("label_status"))
        p = D5 / Path(r.get("sequence", "x")).name
        if st == "confirmed" and r.get("accepted") and p.is_file():
            add(r["gloss"], {"sprint": "day5", "source": r["source"],
                             "video_id": r.get("video_id"), "path": str(p),
                             "sha1": sha(p), "label_basis": "visual-confirmed"})
    for r in load(D6P, []):
        if r.get("label_status") == "confirmed" and r.get("accepted"):
            p = D6 / f"{r['gloss']}_{r['source']}_{r['video_id']}_{r['frame_start']}.npy"
            if p.is_file():
                add(r["gloss"], {"sprint": "day6", "source": r["source"],
                                 "video_id": r["video_id"], "path": str(p),
                                 "sha1": sha(p),
                                 "label_basis": r.get("label_basis", "structural"),
                                 "whole_video": r.get("whole_video")})
    for r in load(FIVEP, []):
        if r.get("label_status") == "confirmed" and r.get("accepted"):
            p = FIVE / f"{r['gloss']}_{r['source']}_{r['video_id']}_{r['frame_start']}.npy"
            if p.is_file():
                add(r["gloss"], {"sprint": "five", "source": r["source"],
                                 "video_id": r["video_id"], "path": str(p),
                                 "sha1": sha(p),
                                 "label_basis": "visually confirmed per-clip",
                                 "whole_video": r.get("whole_video")})

    # duplicate check across every confirmed auxiliary sequence
    seen, dupes = {}, []
    for g, items in aux.items():
        for it in items:
            h = it.get("sha1")
            if h and h in seen:
                dupes.append({"gloss": g, "sha1": h[:12],
                              "a": seen[h]["path"], "b": it["path"]})
            elif h:
                seen[h] = it

    # video-level overlap with official MS-ASL
    msaasl_videos, msaasl_gv = set(), set()
    for r in load(MANIFEST, {}).get("records", []):
        v = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
        if v:
            msaasl_videos.add(v)
        msaasl_gv.add((str(r.get("gloss", "")).upper(), v))
    aux_videos = {it["video_id"] for items in aux.values() for it in items
                  if it.get("video_id")}
    video_overlap = sorted(aux_videos & msaasl_videos)
    gv_overlap = sorted({f"{g}|{v}" for g, items in aux.items()
                         for it in items if it.get("video_id")
                         for v in [it["video_id"]]} & msaasl_gv)

    classes = []
    for g in sorted(counts):
        m = counts[g]
        a = aux.get(g, [])
        train_total = m["train"] + len(a)
        blockers = []
        if train_total < MIN_TRAIN:
            blockers.append(f"verified train={train_total} < {MIN_TRAIN}")
        if m["val"] < MIN_VAL:
            blockers.append("val=0")
        if m["test"] < MIN_TEST:
            blockers.append("test=0")
        classes.append({
            "gloss": g, "train": m["train"], "val": m["val"], "test": m["test"],
            "official_total": sum(m.values()),
            "aux_confirmed": len(a),
            "aux_by_source": dict(Counter(x["source"] for x in a).most_common()),
            "aux_by_sprint": dict(Counter(x["sprint"] for x in a)),
            "verified_train_total": train_total,
            "usable_total": sum(m.values()) + len(a),
            "trainable": train_total >= 1,
            "defensible": (train_total >= MIN_TRAIN and m["val"] >= MIN_VAL
                           and m["test"] >= MIN_TEST),
            "blockers": blockers,
            "provenance": a,
        })

    trainable = [c["gloss"] for c in classes if c["trainable"]]
    not_trainable = [c["gloss"] for c in classes if not c["trainable"]]
    defensible = [c["gloss"] for c in classes if c["defensible"]]

    # complete 100-class label mapping: index -> gloss, alphabetical
    mapping = {str(i): c for i, c in enumerate(trainable)}

    restored = {}
    for g in TARGETS:
        c = next(x for x in classes if x["gloss"] == g)
        restored[g] = {
            "official_train": c["train"], "official_val": c["val"],
            "official_test": c["test"],
            "aux_confirmed": c["aux_confirmed"],
            "verified_train_total": c["verified_train_total"],
            "aux_by_source": c["aux_by_source"],
            "trainable": c["trainable"],
            "recovered": c["aux_confirmed"] > 0,
        }

    ready = len(not_trainable) == 0
    report = {
        "rule": {"min_verified_train_for_trainable": 1,
                 "min_verified_train_for_defensible": MIN_TRAIN,
                 "min_val": MIN_VAL, "min_test": MIN_TEST},
        "totals": {
            "classes": len(classes),
            "trainable_classes": len(trainable),
            "NOT_trainable": not_trainable,
            "defensible_classes": len(defensible),
            "confirmed_sequences_total": sum(len(v) for v in aux.values()),
            "by_sprint": dict(Counter(x["sprint"] for v in aux.values() for x in v)),
            "by_source": dict(Counter(x["source"] for v in aux.values() for x in v)),
            "duplicate_sequences": len(dupes),
            "aux_videos_shared_with_msasl": len(video_overlap),
            "aux_same_gloss_same_video_as_msasl": len(gv_overlap),
        },
        "five_class_outcome": restored,
        "label_mapping": {
            "class_count": len(mapping),
            "order": "alphabetical",
            "warning": ("msasl100.json and msl30_v3_24.json list vocabulary arrays in a "
                        "non-alphabetical order that disagrees with every trained "
                        "model's index order; this mapping is alphabetical"),
            "map": mapping,
        },
        "training_readiness": {
            "all_100_trainable": ready,
            "verdict": ("READY: every class has at least one verified training example"
                        if ready else
                        f"NOT READY: {len(not_trainable)} class(es) have zero "
                        f"verified training examples: {not_trainable}"),
            "blocking_classes": not_trainable,
            "largest_defensible_vocabulary": len(defensible),
            "training_started": False,
            "note": ("No training was started, as instructed. Even if every class were "
                     "trainable, a 100-class model would be a vocabulary claim only: "
                     "Day 7 showed the 95-class coverage model scored 0.0258, and "
                     "that is not a recognition result."),
        },
        "classes": classes,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "readiness_audit.json").write_text(json.dumps(report, indent=2),
                                              encoding="utf-8")

    t = report["totals"]
    print(f"classes audited        : {t['classes']}")
    print(f"confirmed aux sequences: {t['confirmed_sequences_total']}  {t['by_sprint']}")
    print(f"TRAINABLE classes      : {t['trainable_classes']}/100")
    print(f"NOT trainable          : {t['NOT_trainable']}")
    print(f"DEFENSIBLE classes     : {t['defensible_classes']}")
    print(f"duplicate sequences    : {t['duplicate_sequences']}")
    print(f"aux videos shared w/MS : {t['aux_videos_shared_with_msasl']}")
    print(f"same gloss+video as MS : {t['aux_same_gloss_same_video_as_msasl']}")
    print(f"\nFIVE-CLASS OUTCOME:")
    for g, v in restored.items():
        print(f"  {g:<8} official tr/va/te {v['official_train']}/{v['official_val']}/"
              f"{v['official_test']}  +aux {v['aux_confirmed']}  "
              f"verified train {v['verified_train_total']}  "
              f"{'RECOVERED' if v['recovered'] else 'STILL ZERO'}")
    print(f"\nREADINESS: {report['training_readiness']['verdict']}")
    print(f"label mapping size     : {len(mapping)}")
    print(f"wrote {OUT / 'readiness_audit.json'}")


if __name__ == "__main__":
    main()
