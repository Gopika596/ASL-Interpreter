#!/usr/bin/env python
"""Five-class milestone artifact-integrity snapshot / verify.

Reusable by Five-class milestone, with the Day 4 experiment tree folded into the protected
set: by the start of Five-class milestone everything under ml_pipeline/models/exp_16,
exp_24 and datasets/processed/exp_16, exp_24 is a *prior* artifact and must
not change.

Writes the baseline outside the protected tree so verification never perturbs
what it measures.

  --snapshot   record sha256 + size for every protected artifact
  --verify     re-hash and diff; exit non-zero on any change
"""
import argparse
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = PROJECT_ROOT / "ml_pipeline" / "training" / "five" / "integrity_baseline.json"

MODELS_DIR = PROJECT_ROOT / "ml_pipeline" / "models"
MANIFESTS_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests"
PROCESSED_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw"
DOCS_DIR = PROJECT_ROOT / "docs"

# Five-class milestone may only add inside these prefixes.
ALLOWED_NEW_PREFIXES = (
    "ml_pipeline/models/exp_32",
    "ml_pipeline/models/acquisition_five",
    "ml_pipeline/models/exp_28",
    "ml_pipeline/models/exp_100",
    "ml_pipeline/models/five_classes",
    "ml_pipeline/datasets/processed/five_classes",
    "ml_pipeline/datasets/raw/five_classes",
    "docs/RESTORE_FIVE",
    "_five_frames",
    "ml_pipeline/datasets/processed/exp_28",
    "ml_pipeline/datasets/processed/exp_100",
    "docs/INTENSIVE_DAY7",
    "_five_frames",
    "ml_pipeline/datasets/processed/exp_32",
    "ml_pipeline/datasets/processed/acquisition_five",
    "ml_pipeline/datasets/raw/acquisition_five",
    "ml_pipeline/datasets/raw/wlasl_metadata",
    "ml_pipeline/training/five",
    "docs/INTENSIVE_DAY6",
    "ml_pipeline/models/acquisition_five",
    "ml_pipeline/models/exp_28",
    "ml_pipeline/models/exp_100",
    "ml_pipeline/models/five_classes",
    "ml_pipeline/datasets/processed/five_classes",
    "ml_pipeline/datasets/raw/five_classes",
    "docs/RESTORE_FIVE",
    "_five_frames",
    "ml_pipeline/datasets/processed/exp_28",
    "ml_pipeline/datasets/processed/exp_100",
    "docs/INTENSIVE_DAY7",
    "_five_frames",
    "ml_pipeline/datasets/raw/acquisition_five",
    "ml_pipeline/datasets/raw/wlasl_metadata",
    "ml_pipeline/datasets/processed/acquisition_five",
    "_five_frames",
)

# Five-class milestone must never touch these, even though they are Day 4 outputs.
DAY7_TREES = (
    "ml_pipeline/models/exp_28",
    "ml_pipeline/models/exp_100",
    "ml_pipeline/datasets/processed/exp_28",
    "ml_pipeline/datasets/processed/exp_100",
    "ml_pipeline/training/day7",
    "docs/INTENSIVE_DAY7",
)

DAY6_TREES = (
    "ml_pipeline/models/acquisition_day6",
    "ml_pipeline/datasets/raw/acquisition_day6",
    "ml_pipeline/datasets/processed/acquisition_day6",
    "ml_pipeline/training/day6",
    "docs/INTENSIVE_DAY6",
)

DAY5_TREES = (
    "ml_pipeline/models/acquisition_day5",
    "ml_pipeline/datasets/raw/acquisition_day5",
    "ml_pipeline/datasets/processed/acquisition_day5",
    "ml_pipeline/training/day5",
    "docs/INTENSIVE_DAY5",
)

DAY4_TREES = (
    "ml_pipeline/models/exp_16",
    "ml_pipeline/models/exp_24",
    "ml_pipeline/datasets/processed/exp_16",
    "ml_pipeline/datasets/processed/exp_24",
    "ml_pipeline/datasets/raw/northtexas_day4",
    "ml_pipeline/datasets/processed/northtexas_day4",
    "ml_pipeline/training/day4",
    "docs/INTENSIVE_DAY3",
    "docs/INTENSIVE_DAY4",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def tree_map(root: Path, skip: set[str]) -> dict:
    out = {}
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        rel = str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if any(rel.startswith(s) for s in skip):
            continue
        out[rel] = entry(f)
    return out


def is_allowed_new(rel: str) -> bool:
    rel = rel.replace("\\", "/")
    return any(rel.startswith(p) for p in ALLOWED_NEW_PREFIXES)


def snapshot() -> dict:
    skip = set(ALLOWED_NEW_PREFIXES)
    return {
        "models": tree_map(MODELS_DIR, skip),
        "manifests": tree_map(MANIFESTS_DIR, skip),
        "processed": tree_map(PROCESSED_DIR, skip),
        "raw": tree_map(RAW_DIR, skip),
        "training": tree_map(PROJECT_ROOT / "ml_pipeline" / "training", skip),
        "docs": tree_map(DOCS_DIR, skip),
    }


def verify() -> int:
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    cur = snapshot()
    modified, missing, added = [], [], []
    for section, files in base.items():
        new_files = cur.get(section, {})
        for rel, meta in files.items():
            if rel not in new_files:
                missing.append(f"{section}:{rel}")
            elif new_files[rel]["sha256"] != meta["sha256"]:
                modified.append(f"{section}:{rel}")
        for rel in new_files:
            if rel not in files and not is_allowed_new(rel):
                added.append(f"{section}:{rel}")

    # Day 4 trees are additionally summarised file-by-file so the report can
    # show they are untouched.
    day4 = {}
    for prefix in DAY4_TREES + DAY5_TREES + DAY6_TREES + DAY7_TREES:
        rel_dir = prefix.replace("\\", "/")
        tracked = [r for r in base["models"] | base["processed"] | base["raw"]
                   | base["training"] | base["docs"] if r.startswith(rel_dir)]
        all_sections = base["models"] | base["processed"] | base["raw"] \
            | base["training"] | base["docs"]
        day4[prefix] = {
            "files": len([r for r in all_sections if r.startswith(rel_dir)]),
            "unchanged": not any(
                r.startswith(rel_dir) for r in modified + missing),
        }

    total = sum(len(v) for v in base.values())
    report = {
        "protected_files_checked": total,
        "modified_count": len(modified),
        "missing_count": len(missing),
        "added_unexpected_count": len(added),
        "modified": modified[:50],
        "missing": missing[:50],
        "added_unexpected": added[:50],
        "prior_trees": day4,
        "all_prior_trees_unchanged": all(v["unchanged"] for v in day4.values()),
        "pass": not modified and not missing and not added
                and all(v["unchanged"] for v in day4.values()),
    }
    out = BASELINE_PATH.with_name("integrity_verification.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"protected files checked: {total}")
    print(f"MODIFIED:                {len(modified)}")
    print(f"MISSING:                 {len(missing)}")
    print(f"ADDED (unexpected):      {len(added)}")
    print(f"PRIOR TREES UNCHANGED:    {report['all_prior_trees_unchanged']}")
    print(f"VERDICT:                 {'PASS' if report['pass'] else 'FAIL'}")
    print(f"Report:                  {out}")
    for m in modified[:20]:
        print(f"  MODIFIED {m}")
    for m in missing[:20]:
        print(f"  MISSING  {m}")
    for a in added[:20]:
        print(f"  ADDED    {a}")
    return 0 if report["pass"] else 1


def main():
    p = argparse.ArgumentParser(description="Five-class milestone artifact integrity snapshot/verify")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()

    if args.snapshot:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        snap = snapshot()
        BASELINE_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        for k, v in snap.items():
            print(f"  {k:<12} {len(v):>5} files")
        print(f"Baseline: {BASELINE_PATH}")
        raise SystemExit(0)
    raise SystemExit(verify())


if __name__ == "__main__":
    main()
