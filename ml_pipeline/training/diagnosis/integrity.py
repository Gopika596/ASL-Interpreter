#!/usr/bin/env python
"""Integrity snapshot / verify for the accuracy-maxxing diagnosis milestone.

Unlike the earlier per-sprint verifiers this one has no allowlist. It hashes
everything under the dataset, model, training and docs trees, records the
baseline, and on verify reports any file that changed, vanished, or appeared.

    --snapshot   record the current state
    --verify     diff against the recorded state

The prior c99/five baselines are intentionally NOT used here: they predate the
final100 milestone and therefore already contain the eight known c99-tooling
differences, which would mask any change made during this diagnosis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASELINE = ROOT / "ml_pipeline" / "training" / "diagnosis" / "integrity_baseline.json"
OUT_DIR = ROOT / "ml_pipeline" / "models" / "diagnosis"
TREES = [
    ROOT / "ml_pipeline" / "models",
    ROOT / "ml_pipeline" / "datasets",
    ROOT / "ml_pipeline" / "training",
    ROOT / "docs",
]
# This milestone creates only these.
OWN = ("ml_pipeline/models/diagnosis", "ml_pipeline/training/diagnosis",
       "docs/ACCURACY_MAXXING")
SKIP_DIRS = {"__pycache__"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan() -> dict:
    out = {}
    for t in TREES:
        if not t.is_dir():
            continue
        for f in sorted(t.rglob("*")):
            if not f.is_file():
                continue
            if any(part in SKIP_DIRS for part in f.parts):
                continue
            rel = f.relative_to(ROOT).as_posix()
            out[rel] = {"sha256": sha(f), "bytes": f.stat().st_size}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.snapshot:
        s = scan()
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"baseline: {len(s)} files -> {BASELINE}")
        return 0

    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    cur = scan()
    modified = [r for r, m in base.items()
                if r in cur and cur[r]["sha256"] != m["sha256"]]
    missing = [r for r in base if r not in cur]
    added = [r for r in cur if r not in base and not r.startswith(OWN)]

    print(f"files checked : {len(base)}")
    print(f"MODIFIED      : {len(modified)}")
    print(f"MISSING       : {len(missing)}")
    print(f"ADDED (unexpected): {len(added)}")
    for m in modified[:15]:
        print("  MODIFIED", m)
    for m in missing[:15]:
        print("  MISSING ", m)
    for a in added[:15]:
        print("  ADDED   ", a)
    ok = not modified and not missing and not added
    print(f"VERDICT       : {'PASS' if ok else 'FAIL'}")
    (OUT_DIR / "integrity_verification.json").write_text(json.dumps({
        "files_checked": len(base), "modified": modified,
        "missing": missing, "added_unexpected": added, "pass": ok,
        "own_prefixes": list(OWN),
    }, indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())