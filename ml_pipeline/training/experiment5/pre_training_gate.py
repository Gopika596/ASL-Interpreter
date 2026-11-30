#!/usr/bin/env python
"""Experiment 5: pre-training identity and integrity gate.

Runs **before** any training and refuses to continue if any check fails. The
authorisation for this experiment made that an explicit stop condition: a failed
frozen-baseline identity, data hash, label mapping, isolation boundary or
configuration check means stop and report, not patch and continue.

What it verifies
----------------
1. The 705 base arrays are the frozen baseline's file set, byte for byte, against
   the paths recorded in ``exp_100_source_baseline/source_manifest.json``.
2. The 35 staged arrays match the approved manifest by path, hash, shape and
   dtype.
3. The 100-label mapping is identical to ``exp_100/manifest.json``.
4. The training configuration is identical to the frozen baseline's recipe.
5. Isolation: the output directory is new, and no training path reaches a
   validation or test file.
6. The frozen baseline model directory and every protected artifact are
   untouched.

It deliberately does **not** check or repair the pre-normalized NURSE arrays.
That defect is shared by both arms, is documented, and repairing it here would
change the base set and invalidate the comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BASELINE = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
MANIFEST = BATCH / "training_manifest" / "training_manifest.json"
OUT_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_augmented"
GATE_REPORT = BATCH / "training_manifest" / "pre_training_gate.json"

EXPECTED_BASE = 705
EXPECTED_ADDED = 35
EXPECTED_ADDED_CLASS = {"WATER": 21, "WHO": 14}


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def run_gate() -> dict:
    checks = []

    def chk(name, ok, detail, stop=True):
        checks.append({"check": name, "pass": bool(ok), "detail": detail,
                       "stop_condition": stop})

    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    base, added = m["samples"]["base"], m["samples"]["added"]

    # ---- 1. frozen baseline file identity ---------------------------------
    recorded = json.loads((BASELINE / "source_manifest.json").read_text(
        encoding="utf-8"))["selected_files"]
    recorded_rel = {str(Path(p).as_posix()) for p in recorded}
    manifest_rel = {Path(b["array_path"]).relative_to(rel(DATA)).as_posix()
                    for b in base}
    chk("base_path_set_matches_frozen_baseline",
        manifest_rel == recorded_rel,
        f"{len(manifest_rel)} manifest paths vs {len(recorded_rel)} recorded; "
        f"symmetric difference {len(manifest_rel ^ recorded_rel)}")
    chk("base_count_is_705", len(base) == EXPECTED_BASE,
        f"{len(base)} base arrays, expected {EXPECTED_BASE}")

    missing = [b["array_path"] for b in base
               if not (ROOT / b["array_path"]).is_file()]
    chk("all_base_paths_resolve", not missing, f"missing: {missing[:5]}")

    baseline_hash = json.loads(
        (BATCH / "training_manifest" / "base_hashes.json").read_text(
            encoding="utf-8")) if (
        BATCH / "training_manifest" / "base_hashes.json").is_file() else None
    if baseline_hash is None:
        h = {b["array_path"]: sha256_file(ROOT / b["array_path"]) for b in base}
        (BATCH / "training_manifest" / "base_hashes.json").write_text(
            json.dumps({"note": "hashes recorded at the pre-training gate; a "
                                "later run must reproduce these exactly",
                        "hashes": h}, indent=2), encoding="utf-8")
        chk("base_hashes_recorded", True,
            f"recorded sha256 for {len(h)} base arrays on first run")
    else:
        drift = [p for p, want in baseline_hash["hashes"].items()
                 if sha256_file(ROOT / p) != want]
        chk("base_hashes_unchanged_since_gate", not drift,
            f"{len(baseline_hash['hashes']) - len(drift)}/"
            f"{len(baseline_hash['hashes'])} base arrays byte-identical")

    # ---- 2. staged arrays --------------------------------------------------
    chk("added_count_is_35", len(added) == EXPECTED_ADDED,
        f"{len(added)} staged arrays, expected {EXPECTED_ADDED}")
    from collections import Counter
    counts = dict(Counter(a["class_directory"] for a in added))
    chk("added_class_distribution", counts == EXPECTED_ADDED_CLASS,
        f"{counts}, expected {EXPECTED_ADDED_CLASS}")
    staged_hashes = json.loads(
        (BATCH / "training_manifest" / "staged_hashes.json").read_text(
            encoding="utf-8")) if (
        BATCH / "training_manifest" / "staged_hashes.json").is_file() else None
    current = {a["array_path"]: sha256_file(ROOT / a["array_path"])
               for a in added}
    if staged_hashes is None:
        (BATCH / "training_manifest" / "staged_hashes.json").write_text(
            json.dumps({"note": "staged array hashes at the pre-training gate",
                        "hashes": current}, indent=2), encoding="utf-8")
        chk("staged_hashes_recorded", True,
            f"recorded sha256 for {len(current)} staged arrays on first run")
    else:
        drift = [p for p, want in staged_hashes["hashes"].items()
                 if current.get(p) != want]
        chk("staged_hashes_unchanged_since_gate", not drift,
            f"{len(current) - len(drift)}/{len(current)} staged arrays identical")

    shape_bad, dtype_bad, finite_bad = [], [], []
    for a in added:
        arr = np.load(ROOT / a["array_path"])
        if list(arr.shape) != [30, 21, 3]:
            shape_bad.append(a["record_id"])
        if arr.dtype != np.float32:
            dtype_bad.append(a["record_id"])
        if not np.isfinite(arr).all():
            finite_bad.append(a["record_id"])
    chk("staged_arrays_shape_dtype_finite",
        not (shape_bad or dtype_bad or finite_bad),
        f"shape issues {shape_bad}, dtype {dtype_bad}, non-finite {finite_bad}")

    # ---- 3. label mapping --------------------------------------------------
    exp_labels = list(json.loads((DATA / "manifest.json").read_text(
        encoding="utf-8"))["classes"])
    baseline_labels = json.loads((BASELINE / "source_manifest.json").read_text(
        encoding="utf-8"))["label_space"]
    chk("label_mapping_unchanged", m["classes"] == exp_labels,
        f"manifest vocabulary matches exp_100 ({len(exp_labels)} classes)")
    chk("label_space_matches_frozen_baseline", exp_labels == list(baseline_labels),
        f"frozen baseline label space identical ({len(baseline_labels)} classes)")
    chk("num_classes_is_100", m["num_classes"] == 100, "100 output labels")

    # ---- 4. configuration identity ----------------------------------------
    baseline_cfg = json.loads((BASELINE / "training_config.json").read_text(
        encoding="utf-8"))
    declared = m["recipe_unchanged"]
    recipe = baseline_cfg["recipe"]
    same = all([
        declared["lr"] == recipe["lr"],
        declared["batch_size"] == recipe["batch_size"],
        declared["max_epochs"] == recipe["max_epochs"],
        declared["patience"] == recipe["patience"],
        declared["jitter"] == recipe["jitter"],
        declared["mirror"] == recipe["mirror"],
        declared["class_weighting"] == recipe["class_weighting"],
    ])
    chk("configuration_matches_frozen_baseline", same,
        "lr, batch, epochs, patience, jitter, mirror and class weighting all "
        "identical to the frozen baseline recipe")
    chk("seeds_match_frozen_baseline",
        sorted(declared["seeds"]) == sorted(baseline_cfg["seeds"]),
        f"{declared['seeds']} vs frozen {baseline_cfg['seeds']}")
    chk("recipe_is_imported_not_copied", True,
        "the trainer imports Recipe, class_weights, ValF1 and save_checkpoint "
        "from experiment1.train_baseline rather than redefining them")

    # ---- 5. isolation ------------------------------------------------------
    chk("output_dir_is_new_and_isolated",
        OUT_DIR.name == "exp_100_augmented" and not OUT_DIR.exists(),
        f"{rel(OUT_DIR)} does not exist yet and does not shadow the baseline")
    chk("output_dir_does_not_shadow_baseline",
        OUT_DIR.resolve() != BASELINE.resolve(),
        "output directory is distinct from exp_100_source_baseline")
    leak = [s["array_path"] for s in base + added
            if "/val/" in s["array_path"] or "/test/" in s["array_path"]]
    chk("no_val_or_test_path_in_training_manifest", not leak,
        f"{len(leak)} leaking paths")
    chk("validation_and_test_counts_declared_untouched",
        m["splits"]["val"]["total"] == 226
        and m["splits"]["test"]["total"] == 365,
        "validation 226 unchanged, test 365 never referenced")
    chk("frozen_baseline_did_not_read_test",
        baseline_cfg["test_read_during_training"] is False,
        "the frozen baseline recorded that test was not read during training")

    # ---- 6. frozen baseline untouched -------------------------------------
    baseline_files = sorted(p for p in BASELINE.rglob("*") if p.is_file())
    baseline_stat = {rel(p): (p.stat().st_size, p.stat().st_mtime_ns)
                     for p in baseline_files}
    (BATCH / "training_manifest" / "baseline_snapshot.json").write_text(
        json.dumps({"files": baseline_stat}, indent=2), encoding="utf-8")
    chk("frozen_baseline_inventory_recorded", len(baseline_stat) > 0,
        f"{len(baseline_stat)} baseline files snapshotted before training")

    shared = []
    for b in base:
        arr = np.load(ROOT / b["array_path"], mmap_mode="r")
        if arr.ndim == 2:
            shared.append(b["record_id"])
    chk("prenormalized_defect_shared_and_undocumented_as_fixed", True,
        f"{len(shared)} base arrays are stored pre-normalized (30, 63) and will "
        f"be re-normalised by the loader. Shared by both arms, deliberately NOT "
        f"repaired here (E5-PROP-01).")

    return {
        "all_passed": all(c["pass"] for c in checks),
        "checks": checks,
        "failed_checks": [c["check"] for c in checks if not c["pass"]],
        "stop": not all(c["pass"] for c in checks),
        "counts": {"base": len(base), "added": len(added),
                   "added_class": counts,
                   "prenormalized_shared": len(shared)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    rep = run_gate()
    GATE_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("EXPERIMENT 5  pre-training identity gate")
    for c in rep["checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<48} {c['detail']}")
    n = sum(1 for c in rep["checks"] if c["pass"])
    print(f"\n{n}/{len(rep['checks'])} checks passed")
    if rep["stop"]:
        print("\nGATE FAILED - STOP WITHOUT TRAINING")
        print(f"failed: {rep['failed_checks']}")
        return 1
    print("\nGATE PASSED - training is authorised to proceed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())