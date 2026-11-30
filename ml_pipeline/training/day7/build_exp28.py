#!/usr/bin/env python
"""Build the exp_28 dataset under the documented auxiliary split design.

Split design (fixed before any training, recorded in the manifest):

  train  = official MS-ASL train  +  ALL confirmed auxiliary sequences
  val    = official MS-ASL val                       (selection only)
  test   = official MS-ASL test                      (touched once, at the end)

Rationale, from the Day 6 audit:
  * Selection and evaluation stay on the official MS-ASL splits, so exp_28 is
    comparable with exp_16 and exp_24 rather than being a new measurement
    scale.
  * Auxiliary data has no official split assignment, so it is used for FITTING
    only. Putting it in val would move the selection set; putting it in test
    would break comparability and destroy the guarantee that test was never
    used for selection.
  * Any auxiliary sequence whose (gloss, video) also appears in MS-ASL is
    dropped, so no instance exists on both sides. The Day 6 audit found 0 such
    pairs; the check still runs and its result is recorded.

Official splits are never modified: official files are hard-linked, auxiliary
files are linked from their own isolated tree.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
AUDIT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28" / "final_dataset_audit.json"
MANIFEST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
SPLITS = ("train", "val", "test")


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Build exp_28 dataset")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "ml_pipeline"
                                                     / "datasets" / "processed" / "exp_28")
    args = ap.parse_args()

    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    classes = sorted(audit["eligible_classes"])
    by_gloss = {c["gloss"]: c for c in audit["classes"]}

    # MS-ASL (gloss, video) pairs: any auxiliary clip matching one is dropped.
    msaasl_gv = set()
    for r in json.loads(MANIFEST.read_text(encoding="utf-8")).get("records", []):
        vid = str(r.get("url", "")).rsplit("=", 1)[-1].split("&")[0]
        if vid:
            msaasl_gv.add((str(r.get("gloss", "")).upper(), vid))

    if args.out.exists():
        shutil.rmtree(args.out)

    counts, aux_used, dropped = {}, [], []
    for split in SPLITS:
        counts[split] = {}
        for g in classes:
            src = MSASL / split / g
            n = 0
            if src.is_dir():
                for f in sorted(src.glob("*.npy")):
                    link(f, args.out / split / "official" / g / f.name)
                    n += 1
            counts[split][g] = n

    # auxiliary -> train only
    for g in classes:
        for it in by_gloss[g]["aux_provenance"]:
            vid = it.get("video_id")
            if vid and (g, vid) in msaasl_gv:
                dropped.append({"gloss": g, "video_id": vid,
                                "reason": "same gloss+video already in MS-ASL"})
                continue
            p = it.get("path")
            if not p:
                continue
            src = PROJECT_ROOT / p
            if not src.is_file():
                dropped.append({"gloss": g, "video_id": vid,
                                "reason": f"missing file {p}"})
                continue
            name = Path(p).name
            link(src, args.out / "train" / "auxiliary" / g / name)
            counts["train"][g] += 1
            aux_used.append({
                "gloss": g, "file": name, "sprint": it.get("sprint"),
                "source": it.get("source"), "video_id": vid,
                "label_basis": it.get("label_basis"),
                "visually_sampled": it.get("visually_sampled", False),
            })

    manifest = {
        "experiment": "exp_28",
        "num_classes": len(classes),
        "classes": classes,
        "class_order": "alphabetical (matches word_labels.json)",
        "label_order_warning": (
            "msasl100.json and msasl100_v3_24.json list their vocabulary arrays in a "
            "non-alphabetical order that disagrees with every trained model's index "
            "order. This dataset and word_labels.json both use alphabetical order."),
        "split_design": {
            "train": "official MS-ASL train + all confirmed auxiliary sequences",
            "val": "official MS-ASL val only",
            "test": "official MS-ASL test only",
            "auxiliary_used_for": "fitting only",
            "why": ("keeps selection and evaluation on the official MS-ASL splits so "
                    "results stay comparable with exp_16 / exp_24"),
            "duplicates_dropped": dropped,
            "duplicate_rule": "auxiliary (gloss, video) also present in MS-ASL",
        },
        "split_counts": {s: sum(counts[s].values()) for s in SPLITS},
        "official_counts": {
            s: sum(1 for k, v in counts[s].items()) and
               sum(by_gloss[g]["msasl_total"] - sum(by_gloss[g][x] for x in SPLITS if x != s)
                   for g in classes) if False else None for s in SPLITS},
        "per_class_counts": counts,
        "auxiliary_sequences": aux_used,
        "auxiliary_count": len(aux_used),
        "auxiliary_by_source": dict(Counter(a["source"] for a in aux_used).most_common()),
        "auxiliary_by_sprint": dict(Counter(a["sprint"] for a in aux_used)),
        "classes_relying_on_auxiliary": sorted({
            g for g in classes
            if sum(1 for a in aux_used if a["gloss"] == g) > 0
            and by_gloss[g]["train"] < 10}),
        "link_mode": "hardlink; official sources never modified",
    }
    del manifest["official_counts"]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                            encoding="utf-8")
    (PROJECT_ROOT / "ml_pipeline" / "models" / "exp_28"
     / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2),
                                           encoding="utf-8")

    print(f"classes: {len(classes)}")
    for s in SPLITS:
        print(f"  {s:<5}: {manifest['split_counts'][s]}")
    print(f"auxiliary used : {len(aux_used)}  {manifest['auxiliary_by_source']}")
    print(f"dropped dupes  : {len(dropped)}")
    print(f"classes relying on auxiliary: {manifest['classes_relying_on_auxiliary']}")
    print(f"\n{'CLASS':<12}{'TRAIN':>7}{'VAL':>6}{'TEST':>6}{'AUX':>5}")
    for g in classes:
        aux_n = sum(1 for a in aux_used if a["gloss"] == g)
        print(f"{g:<12}{counts['train'][g]:>7}{counts['val'][g]:>6}{counts['test'][g]:>6}{aux_n:>5}")
    print(f"\nwrote {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
