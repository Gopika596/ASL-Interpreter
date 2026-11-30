#!/usr/bin/env python
"""Build the isolated 99-class dataset.

Vocabulary: every class with at least one verified training example, minus
NURSE (documented exclusion, see split_coverage_audit.json).

Split design, fixed before training:
    train  = official MS-ASL train  +  confirmed auxiliary sequences (optional)
    val    = official MS-ASL val  ONLY   (68 of 99 classes contribute)
    test   = official MS-ASL test ONLY   (read once, after selection)

Validation-only selection is therefore over the 68 classes that actually have
a validation example; the other 31 are reported as unmeasurable rather than
quietly scored. Auxiliary data is optional because Day 7 measured that it cost
5.3 accuracy points on shared classes; the sweep runs both settings and lets
validation decide.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MSASL = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
COVERAGE = ROOT / "ml_pipeline" / "models" / "exp_99" / "split_coverage_audit.json"
READINESS = ROOT / "ml_pipeline" / "models" / "five_classes" / "readiness_audit.json"
OUT_MODEL = ROOT / "ml_pipeline" / "models" / "exp_99"
SPLITS = ("train", "val", "test")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-aux", action="store_true",
                    help="include confirmed auxiliary sequences in train")
    ap.add_argument("--label", default="", help="variant name recorded in the manifest")
    args = ap.parse_args()

    cov = json.loads(COVERAGE.read_text(encoding="utf-8"))
    aud = {c["gloss"]: c for c in json.loads(READINESS.read_text(encoding="utf-8"))["classes"]}
    classes = sorted(cov["groups"]["measurable"] + cov["groups"]["meets_train_floor_but_not_measurable"]
                     + cov["groups"]["below_train_floor"])
    classes = sorted(set(classes) & set(cov["classes"][0:0] or
                                         [c["gloss"] for c in cov["classes"]]))
    assert len(classes) == 99, f"expected 99 classes, got {len(classes)}"

    if args.out.exists():
        shutil.rmtree(args.out)
    counts = {s: {} for s in SPLITS}
    for s in SPLITS:
        for g in classes:
            src = MSASL / s / g
            n = 0
            if src.is_dir():
                for f in sorted(src.glob("*.npy")):
                    link(f, args.out / s / "official" / g / f.name)
                    n += 1
            counts[s][g] = n

    aux_used = []
    if args.use_aux:
        for g in classes:
            for it in aud[g]["provenance"]:
                p = it.get("path")
                if not p or not (ROOT / p).is_file():
                    continue
                name = f"aux_{Path(p).name}"
                link(ROOT / p, args.out / "train" / "auxiliary" / g / name)
                counts["train"][g] += 1
                aux_used.append({"gloss": g, "source": it.get("source"),
                                 "sprint": it.get("sprint"),
                                 "label_basis": it.get("label_basis")})

    with_val = [c for c in cov["classes"] if c["gloss"] in set(classes)
                and c["has_val"]]
    with_test = [c for c in cov["classes"] if c["gloss"] in set(classes)
                 and c["has_test"]]
    manifest = {
        "experiment": "exp_99",
        "variant": args.label or ("with_aux" if args.use_aux else "official_only"),
        "num_classes": len(classes),
        "classes": classes,
        "class_order": "alphabetical (matches word_labels.json)",
        "excluded": {"classes": cov["vocabulary"]["excluded"],
                     "reason": cov["vocabulary"]["exclusion_reason"]},
        "auxiliary_included": args.use_aux,
        "auxiliary_count": len(aux_used),
        "auxiliary_by_source": dict(Counter(a["source"] for a in aux_used).most_common()),
        "split_design": {
            "train": "official MS-ASL train" + (" + confirmed auxiliary" if args.use_aux else ""),
            "val": "official MS-ASL val only",
            "test": "official MS-ASL test only, read once after selection",
            "why": ("selection and evaluation stay on the official MS-ASL splits so "
                    "the result is comparable with exp_24 / exp_28"),
        },
        "selection_scope": {
            "note": ("validation-only checkpoint selection is possible for these "
                     "classes only; the rest have no validation example"),
            "classes_with_val": sorted(c["gloss"] for c in with_val),
            "classes_without_val": sorted(c["gloss"] for c in cov["classes"]
                                          if not c["has_val"] and c["gloss"] in set(classes)),
            "classes_with_test": sorted(c["gloss"] for c in with_test),
        },
        "measurement_scope": {
            "measurable_classes": cov["groups"]["measurable"],
            "count": len(cov["groups"]["measurable"]),
            "test_samples_total": sum(c["test"] for c in cov["classes"]),
            "test_samples_from_measurable": cov["split_coverage"][
                "test_samples_measurable_classes"],
            "warning": ("a blended 99-class score is a VOCABULARY measure. Only the "
                        "measurable-class subset supports a recognition claim."),
        },
        "split_counts": {s: sum(counts[s].values()) for s in SPLITS},
        "per_class_counts": counts,
        "link_mode": "hardlink; official sources never modified",
        "no_fabrication": cov["no_fabrication_statement"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                            encoding="utf-8")

    print(f"variant      : {manifest['variant']}")
    print(f"classes      : {len(classes)}")
    for s in SPLITS:
        print(f"  {s:<5}: {manifest['split_counts'][s]}")
    print(f"auxiliary    : {len(aux_used)}  {manifest['auxiliary_by_source']}")
    print(f"with val     : {len(manifest['selection_scope']['classes_with_val'])}")
    print(f"without val  : {len(manifest['selection_scope']['classes_without_val'])}")
    print(f"with test    : {len(manifest['selection_scope']['classes_with_test'])}")
    print(f"\nwrote {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
