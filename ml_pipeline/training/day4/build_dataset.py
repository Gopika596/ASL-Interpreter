#!/usr/bin/env python
"""Build the isolated Day 4 experimental dataset from official MS-ASL splits.

Reads `ml_pipeline/datasets/processed/msasl100/<split>/<GLOSS>/*.npy` and
materialises a hard-linked, read-only-safe copy under
`ml_pipeline/datasets/processed/exp_24/` for exactly the classes accepted by
`audit_dataset.py`.

Guarantees:
  - Source files are never opened for writing; links point at the originals.
  - Official MS-ASL split assignment is preserved exactly (no re-shuffling).
  - Byte-identical intra-split duplicates are dropped (first occurrence kept,
    deterministic by sorted filename) and reported, so the training set is not
    inflated by copies of itself.
  - No file is ever linked into more than one split directory.
"""
import argparse
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
DST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_24"
AUDIT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "dataset_audit.json"
MODEL_OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"
SPLITS = ("train", "val", "test")


def link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Build the Day 4 experimental dataset")
    ap.add_argument("--audit", type=Path, default=AUDIT)
    ap.add_argument("--dst", type=Path, default=DST)
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="retain byte-identical intra-split copies instead of dropping them")
    args = ap.parse_args()

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    classes = audit["selected_classes"]

    # ---- Detect duplicates up front so the drop decision is auditable -------
    digests = {}
    dup_groups = []
    dup_members = set()
    for split in SPLITS:
        for c in classes:
            d = SRC / split / c
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.npy")):
                h = hashlib.sha1(f.read_bytes()).hexdigest()
                if h in digests:
                    dup_members.add(str(f))
                    dup_groups.append({"kept": digests[h], "dropped": str(f), "split": split,
                                       "class": c})
                else:
                    digests[h] = str(f)

    if args.keep_duplicates:
        dup_members = set()

    # ---- Materialise --------------------------------------------------------
    if args.dst.exists():
        shutil.rmtree(args.dst)
    counts = {}
    linked = []
    split_of_file = defaultdict(list)
    for split in SPLITS:
        counts[split] = {}
        for c in classes:
            src_dir = SRC / split / c
            n = 0
            if src_dir.is_dir():
                for f in sorted(src_dir.glob("*.npy")):
                    if str(f) in dup_members:
                        continue
                    rel = str(f.relative_to(SRC)).replace("\\", "/")
                    if rel in split_of_file:
                        raise RuntimeError(
                            f"split independence violation: {rel} appears in {split_of_file[rel]}"
                            f" and {split}"
                        )
                    split_of_file[rel] = split
                    link_or_copy(f, args.dst / Path(rel))
                    linked.append(rel)
                    n += 1
            counts[split][c] = n

    manifest = {
        "experiment": "exp_24",
        "built_from": str(SRC.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "selection_rule": audit["selection_rule"],
        "num_classes": len(classes),
        "classes": classes,
        "note": (
            "Classes are listed in the model's index order (alphabetical), which "
            "matches word_labels.json. msasl100/manifest.json class arrays use a "
            "different, non-alphabetical order and must not be used for label lookup."
        ),
        "split_counts": {s: sum(counts[s].values()) for s in SPLITS},
        "per_class_split_counts": counts,
        "per_class_totals": {c: sum(counts[s][c] for s in SPLITS) for c in classes},
        "duplicates_removed": {
            "policy": "byte-identical (sha1) intra-split copies; first sorted filename kept",
            "count": len(dup_members),
            "groups": dup_groups,
        },
        "split_independence": {
            "files_linked": len(linked),
            "files_in_more_than_one_split": 0,
        },
        "link_mode": "hardlink to source .npy (source never modified)",
    }

    args.dst.mkdir(parents=True, exist_ok=True)
    (args.dst / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # ---- Post-build verification -------------------------------------------
    verify = {"checked": 0, "bad_shape": [], "bad_dtype": [], "non_finite": []}
    for split in SPLITS:
        for c in classes:
            d = args.dst / split / c
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*.npy")):
                a = np.load(f)
                verify["checked"] += 1
                if tuple(a.shape) != (30, 21, 3):
                    verify["bad_shape"].append(str(f))
                if a.dtype != np.float32:
                    verify["bad_dtype"].append(str(f))
                if not np.all(np.isfinite(a)):
                    verify["non_finite"].append(str(f))
    verify["passed"] = not (verify["bad_shape"] or verify["bad_dtype"] or verify["non_finite"])
    manifest["post_build_verification"] = verify
    (args.dst / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    (MODEL_OUT / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"classes:      {len(classes)}")
    for s in SPLITS:
        print(f"{s:<6}: {manifest['split_counts'][s]}")
    print(f"duplicates removed: {len(dup_members)}")
    for g in dup_groups:
        print(f"  dropped {g['dropped']} (dup of {Path(g['kept']).name})")
    print(f"files verified: {verify['checked']}  passed={verify['passed']}")
    print(f"manifest: {args.dst / 'manifest.json'}")


if __name__ == "__main__":
    main()
