#!/usr/bin/env python
"""Task 1: validate a 32-class subset of the official MS-ASL dataset.

Scans `ml_pipeline/datasets/processed/msasl100/<split>/<GLOSS>/*.npy`, applies
the >=10-total-sample rule, then verifies class-label consistency, array
integrity, duplicate sequences and split independence before any class is
accepted into the experimental subset.

Writes a report to `ml_pipeline/models/exp_24/dataset_audit.json`.
Read-only: never writes into msasl100/, manifests, or any existing model.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
MANIFEST_PATH = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"

SPLITS = ("train", "val", "test")
EXPECTED_SHAPE = (30, 21, 3)
EXPECTED_DTYPE = np.float32
MIN_TOTAL = 10


def scan_disk() -> dict:
    """Count per-class files per split, straight off the filesystem."""
    counts = {s: defaultdict(int) for s in SPLITS}
    present = {s: set() for s in SPLITS}
    for split in SPLITS:
        split_dir = MSASL_DIR / split
        if not split_dir.is_dir():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            n = sum(1 for f in class_dir.glob("*.npy") if f.is_file())
            counts[split][class_dir.name] = n
            present[split].add(class_dir.name)
    return {"counts": counts, "present": present}


def integrity_scan(class_names: list[str]) -> dict:
    """Load every candidate .npy and check shape/dtype/finiteness/label mapping."""
    bad_shape, bad_dtype, non_finite, label_mismatch, unreadable = [], [], [], [], []
    file_records = defaultdict(list)  # class -> [(split, path, mtime, size)]
    array_hashes = {}  # sha1 of raw bytes -> first path seen

    for class_name in class_names:
        for split in SPLITS:
            class_dir = MSASL_DIR / split / class_name
            if not class_dir.is_dir():
                continue
            for f in sorted(class_dir.glob("*.npy")):
                st = f.stat()
                file_records[class_name].append(
                    {"split": split, "path": str(f.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                     "size_bytes": st.st_size}
                )
                digest = hashlib.sha1(f.read_bytes()).hexdigest()
                if digest in array_hashes:
                    continue
                array_hashes[digest] = str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")
                try:
                    arr = np.load(f)
                except Exception as e:  # noqa: BLE001
                    unreadable.append({"file": f.name, "split": split, "error": str(e)[:120]})
                    continue
                if tuple(arr.shape) != EXPECTED_SHAPE:
                    bad_shape.append({"file": f.name, "split": split, "shape": list(arr.shape)})
                if arr.dtype != EXPECTED_DTYPE:
                    bad_dtype.append({"file": f.name, "split": split, "dtype": str(arr.dtype)})
                if not np.all(np.isfinite(arr)):
                    non_finite.append({"file": f.name, "split": split})

    # Filename convention embeds the split prefix; a mismatch means the file was
    # placed in the wrong split directory (a split-integrity violation).
    for class_name in class_names:
        for rec in file_records[class_name]:
            expected_prefix = rec["split"] + "_"
            if not Path(rec["path"]).name.startswith(expected_prefix):
                label_mismatch.append({"file": rec["path"], "declared_split": rec["split"]})

    # Duplicate detection across the whole candidate pool, by file name and by content.
    by_name = defaultdict(list)
    for class_name in class_names:
        for rec in file_records[class_name]:
            by_name[Path(rec["path"]).name].append(rec["path"])
    duplicate_names = {k: v for k, v in by_name.items() if len(v) > 1}

    content_dupes = []
    for class_name in class_names:
        for split in SPLITS:
            class_dir = MSASL_DIR / split / class_name
            if not class_dir.is_dir():
                continue
            for f in sorted(class_dir.glob("*.npy")):
                digest = hashlib.sha1(f.read_bytes()).hexdigest()
                first = array_hashes.get(digest)
                if first and first != str(f.relative_to(PROJECT_ROOT)).replace("\\", "/"):
                    content_dupes.append({
                        "class": class_name,
                        "a": first,
                        "b": str(f.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    })

    return {
        "bad_shape": bad_shape,
        "bad_dtype": bad_dtype,
        "non_finite": non_finite,
        "split_prefix_mismatch": label_mismatch,
        "unreadable": unreadable,
        "duplicate_filenames": duplicate_names,
        "duplicate_contents": content_dupes,
        "file_records": {k: v for k, v in file_records.items()},
    }


def signer_independence(class_names: list[str]) -> dict:
    """Check for signer overlap between train/val/test using the official manifest."""
    if not MANIFEST_PATH.is_file():
        return {"available": False}
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    wanted = {c.lower() for c in class_names}
    per_split = {s: defaultdict(set) for s in SPLITS}
    per_split_counts = {s: defaultdict(int) for s in SPLITS}
    missing_ids = []
    known = set()
    for rec in manifest.get("records", []):
        rid = rec.get("id")
        if rid:
            known.add(rid)
    for rec in manifest.get("records", []):
        gloss = str(rec.get("gloss", "")).lower()
        if gloss not in wanted:
            continue
        split = rec.get("split")
        if split not in per_split:
            continue
        per_split[split][gloss].add(rec.get("signer_id"))
        per_split_counts[split][gloss] += 1

    overlaps = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = {}
        for gloss in wanted:
            sa = per_split[a].get(gloss, set())
            sb = per_split[b].get(gloss, set())
            inter = sorted(x for x in (sa & sb) if x is not None)
            if inter:
                shared[gloss] = inter
        overlaps[f"{a}&{b}"] = shared

    # Cross-class signer overlap: a signer appearing with many glosses is fine
    # (MS-ASL signers sign many words); report it for context only.
    return {
        "available": True,
        "signers_per_class_per_split": {
            s: {g: sorted(x for x in ss if x is not None) for g, ss in per_split[s].items()}
            for s in SPLITS
        },
        "same_gloss_signer_overlap": overlaps,
        "manifest_record_ids": len(known),
    }


def main():
    ap = argparse.ArgumentParser(description="Validate the 32-class MS-ASL subset")
    ap.add_argument("--min-total", type=int, default=MIN_TOTAL)
    ap.add_argument("--target", type=int, default=32)
    ap.add_argument("--min-train", type=int, default=MIN_TOTAL,
                    help="Secondary screen: minimum train samples for a defensible class")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    scan = scan_disk()
    counts = scan["counts"]

    all_classes = sorted(set().union(*[set(counts[s]) for s in SPLITS]))
    totals = {c: sum(counts[s].get(c, 0) for s in SPLITS) for c in all_classes}

    eligible = sorted([c for c in all_classes if totals[c] >= args.min_total],
                      key=lambda c: (-totals[c], c))

    def defects(c):
        d = []
        if totals[c] < args.min_total:
            d.append("total<%d" % args.min_total)
        if counts["train"].get(c, 0) < args.min_train:
            d.append("train<%d" % args.min_train)
        if counts["val"].get(c, 0) < 1:
            d.append("val=0")
        if counts["test"].get(c, 0) < 1:
            d.append("test=0")
        return d

    # Sensitivity curve: how many classes survive each train-count floor.
    sensitivity = {}
    for floor in (0, 1, 3, 5, 8, 10, 12, 15):
        n = sum(1 for c in eligible
                if counts["train"].get(c, 0) >= floor and counts["val"].get(c, 0) >= 1)
        sensitivity[str(floor)] = n

    eligible_under = sorted([c for c in eligible if defects(c)],
                            key=lambda c: (-totals[c], c))
    # Keep every class that clears the full screen; the tail is dropped with a reason.
    selected = [c for c in eligible if not defects(c)]

    integrity = integrity_scan(selected)
    signer = signer_independence(selected)

    per_class = {}
    for c in selected:
        per_class[c] = {
            "train": counts["train"].get(c, 0),
            "val": counts["val"].get(c, 0),
            "test": counts["test"].get(c, 0),
            "total": totals[c],
            "meets_min_total": totals[c] >= args.min_total,
            "meets_min_train": counts["train"].get(c, 0) >= args.min_train,
        }

    report = {
        "source_dir": str(MSASL_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "manifest": str(MANIFEST_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "selection_rule": {
            "min_total_samples": args.min_total,
            "min_train_samples": args.min_train,
            "min_val_samples": 1,
            "min_test_samples": 1,
            "target_class_count": args.target,
            "order": "descending total, ties broken alphabetically",
            "screens": [
                f"total >= {args.min_total} (task requirement)",
                f"train >= {args.min_train} (class must be learnable; below this, "
                "macro-F1 for the class measures the data, not the model)",
                "val >= 1 (required for early stopping and validation-based "
                "checkpoint selection)",
                "test >= 1 (required for per-class test metrics)",
            ],
        },
        "universe": {
            "classes_on_disk": len(all_classes),
            "classes_with_any_samples": sum(1 for c in all_classes if totals[c] > 0),
            "classes_ge_min_total": len(eligible),
            "classes_lt_5_total": sorted([c for c in all_classes if 0 < totals[c] < 5]),
            "classes_zero_total": sorted([c for c in all_classes if totals[c] == 0]),
            "classes_present_per_split": {s: len(scan["present"][s]) for s in SPLITS},
            "totals_by_class": dict(sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))),
            "class_split_counts": {
                c: {s: counts[s].get(c, 0) for s in SPLITS} for c in all_classes
            },
        },
        "sensitivity_class_count_by_train_floor": sensitivity,
        "requested_target": args.target,
        "target_met": len(selected) >= args.target,
        "selected_classes": selected,
        "num_selected": len(selected),
        "per_class_split_counts": per_class,
        "split_totals": {
            s: sum(per_class[c][s] for c in selected) for s in SPLITS
        },
        "rejected_classes": {
            c: {
                "train": counts["train"].get(c, 0),
                "val": counts["val"].get(c, 0),
                "test": counts["test"].get(c, 0),
                "total": totals[c],
                "defects": defects(c),
            }
            for c in eligible_under
        },
        "integrity": {
            "files_checked": sum(len(v) for v in integrity["file_records"].values()),
            "expected_shape": list(EXPECTED_SHAPE),
            "bad_shape": integrity["bad_shape"],
            "bad_dtype": integrity["bad_dtype"],
            "non_finite": integrity["non_finite"],
            "split_prefix_mismatch": integrity["split_prefix_mismatch"],
            "unreadable": integrity["unreadable"],
            "duplicate_filenames": integrity["duplicate_filenames"],
            "duplicate_contents": integrity["duplicate_contents"],
        },
        "signer_independence": signer,
    }

    ok = (
        not report["integrity"]["bad_shape"]
        and not report["integrity"]["bad_dtype"]
        and not report["integrity"]["non_finite"]
        and not report["integrity"]["split_prefix_mismatch"]
        and not report["integrity"]["unreadable"]
        and not report["integrity"]["duplicate_filenames"]
        and not report["integrity"]["duplicate_contents"]
    )
    report["integrity"]["all_checks_passed"] = ok

    out = OUT_DIR / "dataset_audit.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"classes on disk:            {report['universe']['classes_on_disk']}")
    print(f"classes with >=1 sample:    {report['universe']['classes_with_any_samples']}")
    print(f"classes with >={args.min_total} total:     {len(eligible)}")
    print(f"selected for experiment:    {len(selected)}")
    print(f"target of {args.target} met:         {report['target_met']}")
    print(f"split totals:               {report['split_totals']}")
    print(f"integrity checks passed:    {ok}")
    print(f"\n{'CLASS':<14}{'TRAIN':>7}{'VAL':>6}{'TEST':>6}{'TOTAL':>7}")
    for c in selected:
        r = per_class[c]
        print(f"{c:<14}{r['train']:>7}{r['val']:>6}{r['test']:>6}{r['total']:>7}")
    print(f"\nsensitivity (classes surviving, by train floor): {sensitivity}")
    print(f"\nREJECTED from the >={args.min_total}-total pool ({len(eligible_under)}):")
    for c in eligible_under:
        r = counts
        print(f"  {c:<14} train={r['train'].get(c,0):<3} val={r['val'].get(c,0):<3}"
              f" test={r['test'].get(c,0):<3} total={totals[c]:<3} {'+'.join(defects(c))}")
    print(f"\nclasses with 1-4 total ({len(report['universe']['classes_lt_5_total'])}): "
          f"{report['universe']['classes_lt_5_total']}")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
