#!/usr/bin/env python
"""Experiment 1 artifact-integrity snapshot / verify.

Experiment 1 changes training source selection only. The protected set is
everything that must be byte-identical before and after:

  * app/                                  production inference, untouched
  * ml_pipeline/datasets/processed/exp_100 the 100-class split, untouched
  * ml_pipeline/models/final100/           the existing baseline model + artifacts
  * ml_pipeline/training/c99/              the legacy loader that contains the bug

New work may only land under ml_pipeline/models/exp_100_source_baseline,
ml_pipeline/training/experiment1, docs/, and tests/.

  --snapshot   record sha256 + size for every protected artifact
  --verify     re-hash and diff; exit non-zero on any change

The baseline file lives inside the new experiment's own tree, so writing it
never perturbs what it measures.
"""
import argparse
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"

# Trees that must be byte-identical before and after experiment 1.
#
# `ml_pipeline/training/final100` is included because this gate protects
# `ml_pipeline/models/final100` but must also cover the training code that
# produced it; without it an edit to final100/build_dataset.py would pass this
# gate silently.
#
# Known divergence, recorded rather than papered over: the two pre-existing
# gates (ml_pipeline/training/c99/integrity_baseline.py and
# ml_pipeline/training/final100/integrity_baseline.py) do not list this
# experiment's tree in their own allow-lists, so they will report the new
# experiment1 files as added. A single tree cannot satisfy all three gates with
# three independent allow-lists; this script is the authoritative one for
# experiment 1.
PROTECTED_TREES = (
    "app",
    "ml_pipeline/datasets/processed/exp_100",
    "ml_pipeline/models/final100",
    "ml_pipeline/training/c99",
    "ml_pipeline/training/final100",
)

# Experiment 1 may only add inside these prefixes.
ALLOWED_NEW_PREFIXES = (
    "ml_pipeline/models/exp_100_source_baseline",
    "ml_pipeline/training/experiment1",
    "docs/",
    "tests/",
)

# Named profiles so later experiments reuse this gate instead of forking a
# fourth near-identical copy. A profile is only the protected tree set, the
# allow-list and where the baseline is written; the hashing and comparison logic
# below is shared by every profile.
PROFILES = {
    "experiment1": {
        "out_dir": "ml_pipeline/models/exp_100_source_baseline",
        "protected": PROTECTED_TREES,
        "allowed_new": ALLOWED_NEW_PREFIXES,
    },
    "experiment2": {
        "out_dir": "ml_pipeline/models/exp_100_balanced",
        # Adds the experiment 1 baseline tree: experiment 2 must not disturb the
        # model it is compared against.
        "protected": PROTECTED_TREES + (
            "ml_pipeline/models/exp_100_source_baseline",
            "ml_pipeline/training/experiment1",
        ),
        "allowed_new": (
            "ml_pipeline/models/exp_100_balanced",
            "ml_pipeline/training/experiment2",
            "docs/",
            "tests/",
        ),
    },
    "experiment3": {
        "out_dir": "ml_pipeline/models/exp_100_official_aux",
        # Adds the experiment 2 arm: experiment 3 compares against experiment 1
        # and must not disturb either earlier experiment's model or code.
        "protected": PROTECTED_TREES + (
            "ml_pipeline/models/exp_100_source_baseline",
            "ml_pipeline/models/exp_100_balanced",
            "ml_pipeline/training/experiment1",
            "ml_pipeline/training/experiment2",
        ),
        "allowed_new": (
            "ml_pipeline/models/exp_100_official_aux",
            "ml_pipeline/training/experiment3",
            "docs/",
            "tests/",
        ),
    },
}

ACTIVE = {"profile": None, "out": OUT_DIR, "protected": PROTECTED_TREES,
          "allowed": ALLOWED_NEW_PREFIXES}


def use_profile(name):
    """Select a named profile. Unknown names raise rather than fall back."""
    if name not in PROFILES:
        raise SystemExit(
            f"unknown integrity profile {name!r}; expected one of "
            f"{sorted(PROFILES)}")
    p = PROFILES[name]
    ACTIVE["profile"] = name
    ACTIVE["out"] = PROJECT_ROOT / p["out_dir"]
    ACTIVE["protected"] = p["protected"]
    ACTIVE["allowed"] = p["allowed_new"]
    return ACTIVE


def baseline_path() -> Path:
    return ACTIVE["out"] / "integrity_baseline.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def skip_caches(path: Path) -> bool:
    parts = set(path.parts)
    return "__pycache__" in parts or path.suffix in {".pyc"}


def tree_map(rel_dir: str) -> dict:
    out = {}
    root = PROJECT_ROOT / rel_dir
    if not root.is_dir():
        return out
    for f in sorted(root.rglob("*")):
        if not f.is_file() or skip_caches(f):
            continue
        rel = str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")
        if any(rel.startswith(p) for p in ACTIVE["allowed"]):
            continue
        out[rel] = entry(f)
    return out


def snapshot() -> dict:
    return {rel: tree_map(rel) for rel in ACTIVE["protected"]}


def is_allowed_new(rel: str) -> bool:
    rel = rel.replace("\\", "/")
    return any(rel.startswith(p) for p in ACTIVE["allowed"])


def verify() -> int:
    base = json.loads(baseline_path().read_text(encoding="utf-8"))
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

    total = sum(len(v) for v in base.values())
    per_tree = {}
    for section, files in base.items():
        now = cur.get(section, {})
        per_tree[section] = {
            "files": len(files),
            "unchanged": not any(
                s.startswith(f"{section}:") for s in modified + missing),
        }

    report = {
        "protected_files_checked": total,
        "modified_count": len(modified),
        "missing_count": len(missing),
        "added_unexpected_count": len(added),
        "modified": modified[:50],
        "missing": missing[:50],
        "added_unexpected": added[:50],
        "protected_trees": per_tree,
        "all_protected_trees_unchanged": all(
            v["unchanged"] for v in per_tree.values()),
        "allowed_new_prefixes": list(ALLOWED_NEW_PREFIXES),
        "pass": not modified and not missing and not added
                and all(v["unchanged"] for v in per_tree.values()),
    }
    out = baseline_path().with_name("integrity_verification.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"protected files checked: {total}")
    print(f"MODIFIED:                {len(modified)}")
    print(f"MISSING:                 {len(missing)}")
    print(f"ADDED (unexpected):      {len(added)}")
    print(f"PROTECTED TREES UNCHANGED:{report['all_protected_trees_unchanged']}")
    print(f"VERDICT:                 {'PASS' if report['pass'] else 'FAIL'}")
    print(f"Report:                  {out}")
    for m in modified[:20]:
        print(f"  MODIFIED {m}")
    for m in missing[:20]:
        print(f"  MISSING  {m}")
    for a in added[:20]:
        print(f"  ADDED    {a}")
    return 0 if report["pass"] else 1


def compare_against(baseline_path):
    """Diff the current tree against an arbitrary recorded baseline.

    Used to account for changes made after a baseline was taken, so an
    intentional edit is declared rather than silently absorbed into a fresh
    baseline.
    """
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    cur = snapshot()
    changed, missing, added = [], [], []
    for section, files in base.items():
        now = cur.get(section, {})
        for rel, meta in files.items():
            if rel not in now:
                missing.append(f"{section}:{rel}")
            elif now[rel]["sha256"] != meta["sha256"]:
                changed.append(f"{section}:{rel}")
        for rel in now:
            if rel not in files and not is_allowed_new(rel):
                added.append(f"{section}:{rel}")
    return {
        "compared_against": str(Path(baseline_path)),
        "changed_count": len(changed),
        "missing_count": len(missing),
        "added_unexpected_count": len(added),
        "changed": changed,
        "missing": missing,
        "added_unexpected": added,
        "trees_in_baseline": sorted(base),
    }


def main():
    p = argparse.ArgumentParser(
        description="Protected-artifact integrity snapshot/verify. "
                    "Profiles share one implementation so each experiment does "
                    "not fork another near-identical copy.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--compare", type=Path,
                   help="diff the working tree against another recorded baseline")
    p.add_argument("--profile", default="experiment1",
                   choices=sorted(PROFILES),
                   help="which protected-tree set and baseline location to use")
    args = p.parse_args()

    use_profile(args.profile)

    if args.snapshot:
        ACTIVE["out"].mkdir(parents=True, exist_ok=True)
        snap = snapshot()
        baseline_path().write_text(json.dumps(snap, indent=2), encoding="utf-8")
        print(f"profile: {ACTIVE['profile']}")
        for k, v in snap.items():
            print(f"  {k:<48} {len(v):>5} files")
        print(f"Baseline: {baseline_path()}")
        raise SystemExit(0)

    if args.compare:
        report = compare_against(args.compare)
        out = baseline_path().with_name("integrity_comparison.json")
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"compared against: {report['compared_against']}")
        print(f"CHANGED:  {report['changed_count']}")
        print(f"MISSING:  {report['missing_count']}")
        print(f"ADDED:    {report['added_unexpected_count']}")
        for c in report["changed"]:
            print(f"  CHANGED {c}")
        for m in report["missing"]:
            print(f"  MISSING {m}")
        for a in report["added_unexpected"]:
            print(f"  ADDED   {a}")
        print(f"Report: {out}")
        raise SystemExit(0)

    raise SystemExit(verify())


if __name__ == "__main__":
    main()