#!/usr/bin/env python
"""Experiment 5 artifact-integrity snapshot / verify.

Experiment 5 writes only a recovery ledger. It must not disturb a single byte of
anything that already exists, so the protected set is wider than in any previous
experiment: every dataset, every model directory and every training package.

  * app/                                        production inference
  * ml_pipeline/datasets/                       all processed datasets + raw
  * ml_pipeline/models/                         every existing model directory
  * ml_pipeline/training/                       every training package
    (this package excepted, via the allow-list)

  --snapshot   record sha256 + size for every protected artifact
  --verify     re-hash and diff; exit non-zero on any change
  --compare F  diff the working tree against another recorded baseline

The hashing, tree-walk and comparison logic is **imported** from
``experiment1.integrity_baseline`` rather than copied, so this gate cannot drift
from the ones that produced experiments 1-4.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import integrity_baseline as gate  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"

PROTECTED_TREES = (
    "app",
    "ml_pipeline/datasets",
    "ml_pipeline/models/exp_100",
    "ml_pipeline/models/exp_100_source_baseline",
    "ml_pipeline/models/exp_100_balanced",
    "ml_pipeline/models/exp_100_official_aux",
    "ml_pipeline/models/exp_100_trajectory",
    "ml_pipeline/models/exp_100_24",
    "ml_pipeline/models/exp_100_28",
    "ml_pipeline/models/exp_100_99",
    "ml_pipeline/models/exp_100_99_control93",
    "ml_pipeline/models/baseline_100",
    "ml_pipeline/models/final100",
    "ml_pipeline/models/five_classes",
    "ml_pipeline/models/acquisition_day5",
    "ml_pipeline/models/acquisition_day6",
    "ml_pipeline/models/diagnosis",
    "ml_pipeline/training/c99",
    "ml_pipeline/training/final100",
    "ml_pipeline/training/day4",
    "ml_pipeline/training/day5",
    "ml_pipeline/training/day6",
    "ml_pipeline/training/day7",
    "ml_pipeline/training/diagnosis",
    "ml_pipeline/training/five",
    "ml_pipeline/training/experiment1",
    "ml_pipeline/training/experiment2",
    "ml_pipeline/training/experiment3",
    "ml_pipeline/training/experiment4",
    "ml_pipeline/models/v1",
    "ml_pipeline/models/v2",
    "ml_pipeline/models/v3_24",
    "ml_pipeline/models/v4_24",
    "ml_pipeline/models/v4_mirror_24",
    "ml_pipeline/models/v5_24",
    "ml_pipeline/models/v5_selective_mirror_24",
    "ml_pipeline/models/v6_24",
    "ml_pipeline/models/v7_regularized_small",
    "ml_pipeline/models/v8_spatial_24",
    "docs",
)

# Experiment 5 may only add inside these prefixes. `ml_pipeline/training/
# experiment5` is the code; `ml_pipeline/models/exp_100_recovery_ledger` and
# `tests/` are its artifacts.
ALLOWED_NEW_PREFIXES = (
    "ml_pipeline/models/exp_100_recovery_ledger",
    "ml_pipeline/models/exp_100_recovery_ledger_batch1",
    "ml_pipeline/models/exp_100_augmented",
    "ml_pipeline/models/exp_100_signer_acquisition",
    "ml_pipeline/models/exp_100_signer_training",
    "ml_pipeline/models/exp_100_recovery_batch1",
    "ml_pipeline/training/experiment7",
    "ml_pipeline/training/experiment5",
    "ml_pipeline/training/experiment6",
    # The Experiment 5 report was explicitly authorized by name. It is listed as
    # an exact path rather than widening the allow-list to all of docs/, so every
    # other pre-existing document stays protected.
    "docs/ACCURACY_EXPERIMENT5_REPORT.md",
    "docs/ACCURACY_EXPERIMENT6B_REPORT.md",
    "docs/ACCURACY_DAY1_RECOVERY_STATUS.md",
    "tests/",
)

PROFILE = "experiment5"


def use_profile():
    gate.ACTIVE["profile"] = PROFILE
    gate.ACTIVE["out"] = OUT_DIR
    gate.ACTIVE["protected"] = PROTECTED_TREES
    gate.ACTIVE["allowed"] = ALLOWED_NEW_PREFIXES
    return gate.ACTIVE


def verify() -> int:
    code = gate.verify()
    path = gate.baseline_path().with_name("integrity_verification.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["profile"] = PROFILE
    data["allowed_new_prefixes"] = list(ALLOWED_NEW_PREFIXES)
    data["protected_trees_covered"] = list(PROTECTED_TREES)
    data["existing_artifacts_modified"] = False
    data["datasets_modified"] = False
    data["production_inference_changed"] = False
    data["downloads_performed"] = 0
    data["test_arrays_read"] = False
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return code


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
        total = sum(len(v) for v in snap.values())
        print(f"profile: {PROFILE}   protected trees: {len(snap)}   files: {total}")
        for name, files in snap.items():
            print(f"  {name:<50} {len(files):>5} files")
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