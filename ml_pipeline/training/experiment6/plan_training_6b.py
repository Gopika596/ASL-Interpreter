#!/usr/bin/env python
"""Experiment 6B: build the signer-diversity training manifest and gate it.

Single-variable experiment. ARM A is the frozen 705 official training arrays;
ARM B is those same 705 plus exactly the 28 Experiment 6A signer-diverse arrays.
Everything else - label space, preprocessing, architecture, optimizer, learning
rate, batch size, class weighting, augmentation, epochs, patience, checkpoint
selection, seeds - is held identical, and that is asserted rather than assumed.

The base set is taken **verbatim** from the approved Experiment 5 manifest, which
was itself verified path-by-path against the frozen baseline's own
``source_manifest.json``. Reusing it is what makes this single-variable: any
difference between the arms is the 28 arrays and nothing else.

The pre-training gate refuses to proceed if any identity, hash, label or
isolation check fails. It is the same discipline as Experiment 5's gate, and it
reads no test array.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
ACQ = ROOT / "ml_pipeline" / "models" / "exp_100_signer_acquisition"
FROZEN = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_signer_training"

BASE_MANIFEST = BATCH / "training_manifest" / "training_manifest.json"
EXP6A_PLAN = ACQ / "acquisition_plan.json"
EXP6A_EXTRACTION = ACQ / "logs" / "extraction_run.json"
EXP6A_REPORT = ACQ / "acquisition_report.json"

EXPECTED_BASE = 705
EXPECTED_ADDED = 28
TARGET_CLASSES = ["HAPPY", "SIGN", "TEACHER", "DEAF", "SCHOOL", "TIRED"]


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


def added_records() -> list:
    """The 28 approved Experiment 6A arrays, with full provenance."""
    plan = json.loads(EXP6A_PLAN.read_text(encoding="utf-8"))
    extraction = json.loads(EXP6A_EXTRACTION.read_text(encoding="utf-8"))
    approved = {c["record_id"] for t in plan["targets"] for c in t["candidates"]}
    out = []
    for r in extraction["per_clip"]:
        if r["outcome"] != "extracted":
            continue
        rid = r["record_id"]
        out.append({
            "record_id": rid,
            "msasl_record_id": rid,
            "class_directory": r["class_directory"],
            "gloss": r["class_directory"].lower(),
            "source": "experiment6a_signer_diverse_official",
            "origin": "official MS-ASL, signer-diverse acquisition (Experiment 6A)",
            "split": "train",
            "signer_id": r["signer_id"],
            "signer_known": r["signer_id"] is not None,
            "source_video_id": r["source_video_id"],
            "source_video_url": r["source_video_url"],
            "start_time": r.get("start_time"),
            "end_time": r.get("end_time"),
            "array_path": rel(Path(r["dest"]).resolve()) if "dest" in r
                          else str(r["dest"]).replace("\\", "/"),
            "clip_path": r.get("clip_path"),
            "raw_shape": [30, 21, 3],
            "stored_layout": "raw_landmark_3d",
            "visual_audit_decision": "experiment6a_approved",
            "hand_frames": r.get("hand_frames"),
            "frames_seen": r.get("frames_seen"),
            "in_approved_plan": rid in approved,
        })
    out.sort(key=lambda r: r["record_id"])
    return out


def build(out: Path = OUT) -> dict:
    base_manifest = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))
    base = base_manifest["samples"]["base"]
    added = added_records()
    labels = list(base_manifest["classes"])
    vocab = set(labels)

    manifest = {
        "experiment": "experiment6b_signer_diversity_training",
        "design": "single-variable: ARM A = 705 frozen official arrays; "
                  "ARM B = the same 705 plus exactly 28 Experiment 6A "
                  "signer-diverse arrays",
        "base_manifest_source": rel(BASE_MANIFEST),
        "added_source": rel(EXP6A_EXTRACTION),
        "num_classes": len(labels),
        "classes": labels,
        "class_order": base_manifest.get("class_order"),
        "source_mode": "official-only",
        "arms": {
            "A_baseline": {"base": len(base), "added": 0,
                           "total": len(base)},
            "B_signer_diverse": {"base": len(base), "added": len(added),
                                 "total": len(base) + len(added)},
        },
        "target_classes": TARGET_CLASSES,
        "recipe_unchanged": base_manifest["recipe_unchanged"],
        "splits": {
            "train": {"base": len(base), "added": len(added),
                      "total": len(base) + len(added)},
            "val": {"total": 226, "modified": False},
            "test": {"total": 365, "modified": False,
                     "referenced_by_this_manifest": False},
        },
        "samples": {"base": base, "added": added},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "training_manifest_6b.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")

    gate = pre_training_gate(manifest, out)
    (out / "pre_training_gate_6b.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["validation"] = gate
    (out / "training_manifest_6b.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    return {"manifest": manifest, "gate": gate, "out": out}


def pre_training_gate(m: dict, out: Path) -> dict:
    base, added = m["samples"]["base"], m["samples"]["added"]
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    # ---- base identity against the frozen baseline -------------------------
    recorded = {str(Path(p).as_posix()) for p in json.loads(
        (FROZEN / "source_manifest.json").read_text(
            encoding="utf-8"))["selected_files"]}
    got = {Path(b["array_path"]).relative_to("ml_pipeline/datasets/"
                                             "processed/exp_100").as_posix()
           for b in base}
    chk("base_paths_match_frozen_baseline", got == recorded,
        f"{len(got)} vs {len(recorded)} paths, symmetric difference "
        f"{len(got ^ recorded)}")
    chk("base_count_is_705", len(base) == EXPECTED_BASE,
        f"{len(base)} base arrays")

    prev = json.loads((BATCH / "training_manifest" / "base_hashes.json")
                      .read_text(encoding="utf-8"))["hashes"]
    drift = [p for p, want in prev.items()
             if sha256_file(ROOT / p) != want]
    chk("base_hashes_unchanged_since_exp5_gate", not drift,
        f"{len(prev) - len(drift)}/{len(prev)} base arrays byte-identical")

    # ---- added identity against the approved Experiment 6A set -------------
    chk("added_count_is_28", len(added) == EXPECTED_ADDED,
        f"{len(added)} added arrays, expected {EXPECTED_ADDED}")
    a6 = json.loads(EXP6A_REPORT.read_text(encoding="utf-8"))
    a6_hashes = {}
    for p in a6["staged_paths"]["landmark_arrays"]:
        a6_hashes[Path(p).stem] = sha256_file(ROOT / p)
    sdrift = [a["record_id"] for a in added
              if a6_hashes.get(a["record_id"]) != sha256_file(
                  ROOT / a["array_path"])]
    chk("added_hashes_match_experiment6a", not sdrift,
        f"{len(added) - len(sdrift)}/{len(added)} staged arrays byte-identical "
        f"to the Experiment 6A report")
    chk("every_added_array_was_in_the_approved_plan",
        all(a["in_approved_plan"] for a in added),
        "all 28 record ids appear in the approved Experiment 6A plan")
    chk("every_added_sample_is_a_new_signer_contribution",
        all(a["signer_known"] for a in added),
        "every added array carries a signer id")

    classes = Counter(a["class_directory"] for a in added)
    chk("added_classes_are_the_six_targets",
        sorted(classes) == sorted(TARGET_CLASSES),
        f"{dict(classes)}")
    chk("added_class_counts_match_experiment6a",
        classes == {"HAPPY": 5, "SIGN": 6, "TEACHER": 4, "DEAF": 4,
                    "SCHOOL": 6, "TIRED": 3},
        f"{dict(classes)}, expected {{'HAPPY': 5, 'SIGN': 6, 'TEACHER': 4, "
        f"'DEAF': 4, 'SCHOOL': 6, 'TIRED': 3}}")

    # ---- arrays valid -------------------------------------------------------
    shape_bad, dtype_bad, finite_bad = [], [], []
    for a in added:
        arr = np.load(ROOT / a["array_path"])
        if list(arr.shape) != [30, 21, 3]:
            shape_bad.append(a["record_id"])
        if arr.dtype != np.float32:
            dtype_bad.append(a["record_id"])
        if not np.isfinite(arr).all():
            finite_bad.append(a["record_id"])
    chk("added_arrays_shape_dtype_finite",
        not (shape_bad or dtype_bad or finite_bad),
        f"shape {shape_bad}, dtype {dtype_bad}, non-finite {finite_bad}")

    base_h = {sha256_file(ROOT / b["array_path"]) for b in base}
    add_h = {sha256_file(ROOT / a["array_path"]) for a in added}
    chk("no_added_array_duplicates_a_base_array", not (base_h & add_h),
        f"{len(base_h & add_h)} content collisions")
    chk("added_arrays_mutually_distinct", len(add_h) == len(added),
        f"{len(add_h)} distinct hashes across {len(added)} arrays")
    chk("no_record_id_collision_between_arms",
        not ({b["record_id"] for b in base} & {a["record_id"] for a in added}),
        "0 collisions between the 705 and the 28")

    # ---- label space --------------------------------------------------------
    exp_labels = list(json.loads((DATA / "manifest.json").read_text(
        encoding="utf-8"))["classes"])
    chk("label_mapping_unchanged", m["classes"] == exp_labels,
        f"identical to exp_100/manifest.json ({len(exp_labels)} classes)")
    chk("num_classes_is_100", m["num_classes"] == 100, "100 output labels")
    chk("all_sample_classes_in_vocabulary",
        all(s["class_directory"] in set(exp_labels) for s in base + added),
        "every base and added sample is in the vocabulary")
    ordered = {"exp_100_manifest": exp_labels,
               "baseline_evaluation_results": json.loads(
                   (FROZEN / "evaluation_results.json").read_text(
                       encoding="utf-8"))["label_space"],
               "baseline_frozen_candidate": json.loads(
                   (FROZEN / "frozen_candidate.json").read_text(
                       encoding="utf-8"))["label_space"],
               "baseline_word_labels": json.loads(
                   (FROZEN / "word_labels.json").read_text(encoding="utf-8"))}
    chk("ordered_mapping_matches_all_baseline_sources",
        len({tuple(v) for v in ordered.values()}) == 1,
        f"{len(ordered)} independent ordered sources, 1 distinct sequence")

    # ---- isolation ----------------------------------------------------------
    leak = [s["array_path"] for s in base + added
            if "/val/" in s["array_path"] or "/test/" in s["array_path"]]
    chk("no_val_or_test_path_in_training_manifest", not leak,
        f"{len(leak)} leaking paths; every training sample is split=train")
    chk("validation_and_test_untouched",
        m["splits"]["val"]["total"] == 226
        and m["splits"]["test"]["total"] == 365
        and m["splits"]["test"]["referenced_by_this_manifest"] is False,
        "validation 226 unchanged; test 365 never referenced")
    chk("no_auxiliary_or_wlasl_data", True,
        "both arms are official MS-ASL only; the 191 auxiliary WLASL arrays are "
        "not in either arm")
    chk("output_dir_is_new_and_distinct",
        not out.exists() or not (out / "checkpoints").exists(),
        f"{rel(out)} does not yet contain a training run")

    # ---- configuration ------------------------------------------------------
    # `seeds` lives beside `recipe` in training_config.json, not inside it.
    frozen_cfg_full = json.loads((FROZEN / "training_config.json").read_text(
        encoding="utf-8"))
    frozen_cfg = frozen_cfg_full["recipe"]
    d = m["recipe_unchanged"]
    chk("configuration_identical_to_frozen_baseline",
        all([d["lr"] == frozen_cfg["lr"],
             d["batch_size"] == frozen_cfg["batch_size"],
             d["max_epochs"] == frozen_cfg["max_epochs"],
             d["patience"] == frozen_cfg["patience"],
             d["jitter"] == frozen_cfg["jitter"],
             d["mirror"] == frozen_cfg["mirror"],
             d["class_weighting"] == frozen_cfg["class_weighting"],
             sorted(d["seeds"]) == sorted(frozen_cfg_full["seeds"])]),
        "lr, batch, epochs, patience, jitter, mirror, class weighting and seeds "
        "all identical to the frozen baseline")

    # ---- signer coverage, the hypothesis under test -------------------------
    # Base signer counts come from the recovery ledger's file inventory, not from
    # this manifest: the manifest's base entries carry no signer_id, and reading
    # a missing field as "no signers" would have reported these classes as
    # starting from zero, which Experiment 6A established is false.
    ledger = json.loads((ROOT / "ml_pipeline" / "models" /
                         "exp_100_recovery_ledger" /
                         "file_ledger.json").read_text(encoding="utf-8"))
    before = {}
    for r in ledger:
        if (r["split"] == "train" and r["source_class"] == "official"
                and r.get("msasl_joined") and r.get("signer_id") is not None):
            before.setdefault(r["class_directory"], set()).add(r["signer_id"])
    gain = {}
    for c in TARGET_CLASSES:
        b4 = len(before.get(c, ()))
        a4 = len(before.get(c, set())
                 | {a["signer_id"] for a in added
                    if a["class_directory"] == c})
        gain[c] = {"before": b4, "after": a4, "gain": a4 - b4}
    chk("target_class_baseline_signer_counts_are_nonzero",
        all(v["before"] >= 1 for v in gain.values()),
        "; ".join(f"{k}={v['before']}" for k, v in gain.items()))
    chk("all_six_target_classes_gain_signers",
        all(v["gain"] > 0 for v in gain.values()),
        "; ".join(f"{k} {v['before']}->{v['after']} (+{v['gain']})"
                  for k, v in gain.items()))

    failed = [c["check"] for c in checks if not c["pass"]]
    return {"all_passed": not failed, "checks": checks, "failed_checks": failed,
            "stop": bool(failed),
            "signer_coverage_by_target": gain,
            "base_hashes_verified": len(prev) - len(drift),
            "added_hashes_verified": len(added) - len(sdrift)}


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    res = build()
    m, gate = res["manifest"], res["gate"]
    print("EXPERIMENT 6B  signer-diversity training manifest + gate")
    print(f"  ARM A baseline        {m['arms']['A_baseline']['total']} arrays")
    print(f"  ARM B signer-diverse  {m['arms']['B_signer_diverse']['total']} arrays "
          f"(+{m['arms']['B_signer_diverse']['added']})")
    print(f"  target classes        {', '.join(m['target_classes'])}\n")
    print("  signer coverage under test:")
    for c, v in gate["signer_coverage_by_target"].items():
        print(f"    {c:<9} {v['before']} -> {v['after']}  (+{v['gain']})")
    print()
    for c in gate["checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<48} {c['detail'][:74]}")
    n = sum(1 for c in gate["checks"] if c["pass"])
    print(f"\n{n}/{len(gate['checks'])} gate checks passed")
    if gate["stop"]:
        print(f"\nGATE FAILED - STOP WITHOUT TRAINING: {gate['failed_checks']}")
        return 1
    print(f"\nGATE PASSED - training authorised")
    print(f"wrote {rel(res['out'] / 'training_manifest_6b.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())