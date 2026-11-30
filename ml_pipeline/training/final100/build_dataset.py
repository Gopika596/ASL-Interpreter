#!/usr/bin/env python
"""Build the isolated 100-class dataset.

exp_99_aux (99 classes) plus the 24 newly recovered official MS-ASL NURSE train
sequences. This is the first 100-class dataset this project can build with a
genuine, in-corpus, label-verified training example for every class.

Split design, unchanged and unchanged in substance:
    train = official MS-ASL train (+ confirmed auxiliary for the other 99)
    val   = official MS-ASL val only
    test  = official MS-ASL test only, read once after selection

NURSE's new data comes from the OFFICIAL corpus, so it introduces no domain
shift of the kind the WLASL auxiliary sequences do. Official val/test
assignments are untouched; NURSE's existing 2 val and 3 test sequences stay in
val and test and are never used for fitting.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MSASL = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
NURSE_NPY = ROOT / "ml_pipeline" / "datasets" / "processed" / "final100"
EXP99 = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_99_aux"
READINESS = ROOT / "ml_pipeline" / "models" / "five_classes" / "readiness_audit.json"
NURSE_PROG = ROOT / "ml_pipeline" / "models" / "final100" / "nurse_acquisition_progress.json"
NURSE_LOG = ROOT / "ml_pipeline" / "models" / "final100" / "nurse_label_review_log.json"
OUT = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
SPLITS = ("train", "val", "test")
MIN_TRAIN = 10


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    aud = {c["gloss"]: c for c in
           json.loads(READINESS.read_text(encoding="utf-8"))["classes"]}
    prev = json.loads((EXP99 / "manifest.json").read_text(encoding="utf-8"))
    classes = sorted(list(prev["classes"]) + ["NURSE"])

    nurse = json.loads(NURSE_PROG.read_text(encoding="utf-8"))
    nurse_ok = [r for r in nurse if r.get("accepted") and r.get("label_status") == "confirmed"]
    # caption evidence lives in the review log; it is truncated out of the
    # per-record evidence string, so read it from there rather than re-deriving
    cap_by_id = {l["record_id"]: l["caption_evidence"]
                 for l in json.loads(NURSE_LOG.read_text(encoding="utf-8"))["log"]}

    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {s: {} for s in SPLITS}
    for s in SPLITS:
        for g in classes:
            src = MSASL / s / g
            n = 0
            if src.is_dir():
                for f in sorted(src.glob("*.npy")):
                    link(f, OUT / s / "official" / g / f.name)
                    n += 1
            counts[s][g] = n

    aux_used, nurse_used = [], []
    for g in classes:
        if g == "NURSE":
            continue
        for it in aud[g]["provenance"]:
            p = it.get("path")
            if not p or not (ROOT / p).is_file():
                continue
            name = f"aux_{Path(p).name}"
            link(ROOT / p, OUT / "train" / "auxiliary" / g / name)
            counts["train"][g] += 1
            aux_used.append({"gloss": g, "source": it.get("source"),
                             "sprint": it.get("sprint")})
    for r in nurse_ok:
        src = NURSE_NPY / f"{r['record_id']}.npy"
        if not src.is_file():
            continue
        link(src, OUT / "train" / "official" / "NURSE" / f"nurse_{r['record_id']}.npy")
        counts["train"]["NURSE"] += 1
        nurse_used.append({
            "record_id": r["record_id"], "video_id": r["url"].rsplit("=", 1)[-1],
            "signer_id": r["signer_id"],
            "window_seconds": [r["start_time"], r["end_time"]],
            "corpus": "official MS-ASL", "split": "train",
            "caption_confirmed": bool(cap_by_id.get(r["record_id"])),
        })

    meas, floor_only, below = [], [], []
    for g in classes:
        tr = counts["train"][g]
        has_val, has_test = counts["val"][g] >= 1, counts["test"][g] >= 1
        if tr >= MIN_TRAIN and has_val and has_test:
            meas.append(g)
        elif tr >= MIN_TRAIN:
            floor_only.append(g)
        else:
            below.append(g)

    manifest = {
        "experiment": "exp_100",
        "num_classes": len(classes),
        "classes": classes,
        "class_order": "alphabetical (matches word_labels.json)",
        "variant": "all100_with_auxiliary_plus_nurse_msasl",
        "nurse": {
            "recovered": True,
            "source": "official MS-ASL manifest, train split only",
            "records": len(nurse_used),
            "signers": len({x["signer_id"] for x in nurse_used}),
            "videos": len({x["video_id"] for x in nurse_used}),
            "caption_confirmed": sum(1 for x in nurse_used if x["caption_confirmed"]),
            "reviewed_visually": len(nurse_used),
            "domain_shift": ("none - this is the same corpus as the official "
                             "splits, unlike the WLASL auxiliary sequences"),
            "val_test_untouched": (f"NURSE keeps its official {counts['val']['NURSE']} "
                                   f"val and {counts['test']['NURSE']} test sequences; "
                                   "neither was used for fitting"),
            "detail": nurse_used,
        },
        "auxiliary_count": len(aux_used),
        "auxiliary_by_source": dict(Counter(a["source"] for a in aux_used).most_common()),
        "split_design": {
            "train": "official MS-ASL train for all 100 classes "
                     "(+ confirmed WLASL auxiliary for the other 99)",
            "val": "official MS-ASL val only",
            "test": "official MS-ASL test only, read once after selection",
        },
        "measurement_scope": {
            "measurable_classes": meas,
            "measurable_count": len(meas),
            "meets_train_floor_only": floor_only,
            "below_train_floor": below,
            "classes_without_validation": [g for g in classes if counts["val"][g] == 0],
            "classes_without_test": [g for g in classes if counts["test"][g] == 0],
            "test_samples_total": sum(counts["test"].values()),
            "test_samples_from_measurable": sum(counts["test"][g] for g in meas),
            "warning": ("a blended 100-class score is a VOCABULARY measure; only the "
                        "measurable subset supports a recognition claim"),
        },
        "split_counts": {s: sum(counts[s].values()) for s in SPLITS},
        "per_class_counts": counts,
        "link_mode": "hardlink; official sources never modified",
        "no_fabrication": ("no sample was fabricated, duplicated or synthesised; no "
                           "related sign was substituted for NURSE"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"classes       : {len(classes)}")
    for s in SPLITS:
        print(f"  {s:<5}: {manifest['split_counts'][s]}")
    print(f"NURSE records : {len(nurse_used)}  signers={manifest['nurse']['signers']}  "
          f"videos={manifest['nurse']['videos']}  captions={manifest['nurse']['caption_confirmed']}")
    print(f"NURSE split   : train={counts['train']['NURSE']} "
          f"val={counts['val']['NURSE']} test={counts['test']['NURSE']}")
    print(f"auxiliary     : {len(aux_used)}")
    ms = manifest["measurement_scope"]
    print(f"\nmeasurable    : {ms['measurable_count']}")
    print(f"floor only    : {len(ms['meets_train_floor_only'])} {ms['meets_train_floor_only']}")
    print(f"below floor   : {len(ms['below_train_floor'])}")
    print(f"without val   : {len(ms['classes_without_validation'])}")
    print(f"test from measurable: {ms['test_samples_from_measurable']}"
          f"/{ms['test_samples_total']} "
          f"({ms['test_samples_from_measurable']/ms['test_samples_total']:.1%})")
    print(f"\nwrote {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()