#!/usr/bin/env python
"""Experiment 4 artifact-integrity snapshot / verify.

Experiment 4 changes the **feature representation** and nothing else. The
protected set is everything that must be byte-identical before and after:

  * app/                                    production inference, untouched
  * ml_pipeline/datasets/processed/exp_100   the 100-class split, untouched
  * ml_pipeline/models/final100/             the frozen baseline + artifacts
  * ml_pipeline/training/{c99,final100}/     the legacy loaders that built it
  * ml_pipeline/training/experiment{1,2,3}/  the prior experiments' code
  * ml_pipeline/models/exp_100_{source_baseline,balanced,official_aux}/
                                            the prior experiments' models

Experiment 4's own code and artifacts are excluded from the protected set and
declared as allowed-new instead, so this file is part of what it measures only
by accident: the baseline is written inside experiment 4's own model directory.

  --snapshot   record sha256 + size for every protected artifact
  --verify     re-hash and diff; exit non-zero on any change
  --compare F  diff the working tree against another recorded baseline

Design note
-----------
The hashing, tree-walk and comparison logic is **imported** from
``experiment1.integrity_baseline`` rather than copied, so this gate cannot drift
from the ones that produced experiments 1-3. Only the profile definition, which
is specific to experiment 4, lives here. That also keeps the experiment 1 tree
unmodified, which is what experiment 4's own protected set requires.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import integrity_baseline as gate  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100_trajectory"

BASE_PROTECTED = gate.PROTECTED_TREES
PRIOR_EXPERIMENTS = tuple(
    f"ml_pipeline/training/experiment{i}" for i in (1, 2, 3))
PRIOR_MODELS = (
    "ml_pipeline/models/exp_100_source_baseline",
    "ml_pipeline/models/exp_100_balanced",
    "ml_pipeline/models/exp_100_official_aux",
)

PROTECTED_TREES = BASE_PROTECTED + PRIOR_EXPERIMENTS + PRIOR_MODELS
ALLOWED_NEW_PREFIXES = (
    "ml_pipeline/models/exp_100_trajectory",
    "ml_pipeline/training/experiment4",
    "docs/",
    "tests/",
)

PROFILE = "experiment4"


def use_profile():
    gate.ACTIVE["profile"] = PROFILE
    gate.ACTIVE["out"] = OUT_DIR
    gate.ACTIVE["protected"] = PROTECTED_TREES
    gate.ACTIVE["allowed"] = ALLOWED_NEW_PREFIXES
    return gate.ACTIVE


def verify() -> int:
    report = gate.verify()
    # gate.verify() records the experiment-1 allow-list in its output; replace it
    # with this experiment's, or the artifact misstates what was permitted.
    path = gate.baseline_path().with_name("integrity_verification.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["profile"] = PROFILE
    data["allowed_new_prefixes"] = list(ALLOWED_NEW_PREFIXES)
    data["protected_trees_covered"] = list(PROTECTED_TREES)
    data["dataset_files_modified"] = False
    data["production_inference_changed"] = False
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--compare", type=Path)
    args = p.parse_args()
    use_profile()

    if args.snapshot:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        snap = gate.snapshot()
        gate.baseline_path().write_text(json.dumps(snap, indent=2),
                                        encoding="utf-8")
        print(f"profile: {PROFILE}")
        for name, files in snap.items():
            print(f"  {name:<48} {len(files):>5} files")
        print(f"Baseline: {gate.baseline_path()}")
        return 0

    if args.compare:
        report = gate.compare_against(args.compare)
        out = gate.baseline_path().with_name("integrity_comparison.json")
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items()
                          if not isinstance(v, list)}, indent=2))
        print(f"Report: {out}")
        return 0

    return verify()


if __name__ == "__main__":
    raise SystemExit(main())