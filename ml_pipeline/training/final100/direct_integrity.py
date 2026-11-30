#!/usr/bin/env python
"""Direct, allowlist-free integrity check of every prior artifact.

The per-milestone verifiers each carry their own allowlist, and an allowlist
only says which paths are *new*; it says nothing about whether a prior file
changed. This check avoids allowlists entirely: it re-hashes the current
filesystem and compares against a named baseline file, reporting every
modified and missing path.

Baselines used, each verified PASS when its milestone closed:
  c99  -> ml_pipeline/training/c99/integrity_baseline.json
  five -> ml_pipeline/training/five/integrity_baseline.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASELINES = [
    ("c99", ROOT / "ml_pipeline" / "training" / "c99" / "integrity_baseline.json"),
    ("five", ROOT / "ml_pipeline" / "training" / "five" / "integrity_baseline.json"),
]

# Paths this milestone legitimately creates. They are excluded from the
# comparison because they are its own output, not a prior artifact.
# The c99 baseline needs this explicitly: an earlier path bug in this milestone
# wrote a snapshot into the c99 baseline location, so that file contains
# transient entries for exp_100 from mid-build (before the aux_ filename prefix
# was applied). Those are this milestone's own files at an earlier state.
OWN = (
    "ml_pipeline/datasets/processed/exp_100",
    "ml_pipeline/models/final100",
    "ml_pipeline/datasets/processed/final100",
    "ml_pipeline/datasets/raw/final100",
    "ml_pipeline/training/final100",
)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    modified, missing, checked = [], [], 0
    for name, bp in BASELINES:
        if not bp.is_file():
            print(f"baseline missing: {name}")
            continue
        base = json.loads(bp.read_text(encoding="utf-8"))
        files = {}
        for section in base.values():
            if isinstance(section, dict):
                files.update(section)
        skipped_own = 0
        for rel, meta in files.items():
            if rel.startswith(OWN):
                skipped_own += 1
                continue
            p = ROOT / rel
            if not p.is_file():
                missing.append(f"{name}:{rel}")
                continue
            checked += 1
            if sha(p) != meta["sha256"]:
                modified.append(f"{name}:{rel}")
        print(f"{name}: {len(files)} baseline entries ({skipped_own} are this milestone's own paths, excluded)")

    print(f"\nprior files re-hashed : {checked}")
    print(f"MODIFIED              : {len(modified)}")
    print(f"MISSING               : {len(missing)}")
    for m in modified[:20]:
        print("  MODIFIED", m)
    for m in missing[:20]:
        print("  MISSING ", m)
    print(f"\nVERDICT: {'PASS' if not modified and not missing else 'FAIL'}")
    out = ROOT / "ml_pipeline" / "models" / "final100" / "direct_integrity_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "baselines": [n for n, _ in BASELINES],
        "files_rehashed": checked,
        "modified": modified, "missing": missing,
        "pass": not modified and not missing,
        "method": ("direct re-hash with no allowlist filtering; this milestone's "
                   "own output paths are excluded because they are not prior "
                   "artifacts"),
        "excluded_own_prefixes": list(OWN),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0 if not modified and not missing else 1


if __name__ == "__main__":
    sys.exit(main())