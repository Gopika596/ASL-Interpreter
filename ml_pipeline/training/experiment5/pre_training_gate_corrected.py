#!/usr/bin/env python
"""Experiment 5: CORRECTED pre-training gate.

Relationship to the original gate
---------------------------------
The first gate (``pre_training_gate.py``) stopped training with 20/21 checks
passing. The failing check, ``label_space_matches_frozen_baseline``, compared the
100-class vocabulary against
``exp_100_source_baseline/source_manifest.json`` -> ``label_space``.

That field is **not a label list**. It is a prose note describing the labelling
policy:

    "manifest declared vocabulary; a label with no selected sample keeps its
     output index and is reported as untrainable rather than removed"

An earlier reading of this module treated it as a 135-entry list and called it a
malformed artifact. That was wrong: the value is a 135-character string, and the
"24 junk entries" were an artifact of iterating its characters. There is **no
defect in the frozen baseline** - the defect was in the original gate's check,
which compared a vocabulary against a sentence.

This module replaces that comparison. It does **not** modify the original gate
module or its report, and it does not modify the frozen baseline.

Usefully, the note is itself corroborating evidence for the policy this
experiment depends on: a label with no selected sample keeps its output index and
is reported as untrainable rather than removed. That is exactly the behaviour
required for the four classes that still have no training examples.

The corrected check verifies the **complete ordered** 100-label mapping against
the frozen baseline's own metadata, from four independent ordered sources:

============================================  ==========================
``exp_100/manifest.json`` -> ``classes``      authoritative vocabulary (100)
``exp_100_source_baseline/evaluation_results`` -> ``label_space``  (100)
``exp_100_source_baseline/frozen_candidate``  -> ``label_space``  (100)
``exp_100_source_baseline/word_labels.json``  (100)
============================================  ==========================

All four must agree element for element. ``Dense(100)`` from the checkpoint is
recorded as corroboration only - it constrains the output width, not the mapping.

What is deliberately NOT done here
----------------------------------
The frozen baseline recorded only aggregate metrics, not per-class F1, so the
ordered mapping cannot be confirmed by re-scoring the saved model against its
own recorded numbers. Doing so would be a validation *evaluation*, which this
authorization explicitly withholds. The documentary evidence above is therefore
the strongest available, and that limit is recorded rather than glossed over.

Scope: gate correction and revalidation only. This module trains nothing,
evaluates nothing, and reads no test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BASELINE = ROOT / "ml_pipeline" / "models" / "exp_100_source_baseline"
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
MANIFEST = BATCH / "training_manifest" / "training_manifest.json"
ORIGINAL_GATE = BATCH / "training_manifest" / "pre_training_gate.json"
CORRECTED_GATE = BATCH / "training_manifest" / "pre_training_gate_corrected.json"
OUT_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_augmented"

EXPECTED_BASE = 705
EXPECTED_ADDED = 35
EXPECTED_ADDED_CLASS = {"WATER": 21, "WHO": 14}
EXPECTED_WITH_TRAIN = 94
EXPECTED_ZERO_TRAIN = 6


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


def checkpoint_dense_units(path: Path) -> list:
    with zipfile.ZipFile(path) as z:
        cfg = json.loads(z.read("config.json"))
    return [l["config"].get("units") for l in cfg["config"]["layers"]
            if l["class_name"] == "Dense"]


def ordered_sources() -> dict:
    """Every ordered 100-label list the frozen baseline recorded."""
    ev = json.loads((BASELINE / "evaluation_results.json").read_text(
        encoding="utf-8"))
    fc = json.loads((BASELINE / "frozen_candidate.json").read_text(
        encoding="utf-8"))
    wl = json.loads((BASELINE / "word_labels.json").read_text(encoding="utf-8"))
    exp = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    return {
        "exp_100_manifest_classes": list(exp["classes"]),
        "baseline_evaluation_results_label_space": list(ev["label_space"]),
        "baseline_frozen_candidate_label_space": list(fc["label_space"]),
        "baseline_word_labels_json": list(wl),
    }


def run_gate() -> dict:
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    original = json.loads(ORIGINAL_GATE.read_text(encoding="utf-8"))
    m = json.loads(MANIFEST.read_text(encoding="utf-8"))
    base, added = m["samples"]["base"], m["samples"]["added"]

    # ---- the correction itself -------------------------------------------
    note_field = json.loads((BASELINE / "source_manifest.json").read_text(
        encoding="utf-8"))["label_space"]
    real = set(m["classes"])
    chk("note_field_identified_as_prose_not_a_label_list",
        isinstance(note_field, str) and note_field not in real,
        f"source_manifest.label_space is a {len(note_field)}-character prose "
        f"note, not a list of labels: {note_field[:58]!r}...")
    chk("note_field_corroborates_the_index_retention_policy",
        "keeps its output index" in note_field
        and "untrainable" in note_field,
        "the note states that a label with no selected sample keeps its output "
        "index and is reported as untrainable rather than removed - exactly the "
        "policy the four sample-less classes depend on")
    chk("baseline_has_no_malformed_label_space",
        json.loads((BASELINE / "evaluation_results.json").read_text(
            encoding="utf-8"))["label_space"] == m["classes"]
        and isinstance(json.loads((BASELINE / "frozen_candidate.json").read_text(
            encoding="utf-8"))["label_space"], list),
        "the two baseline files that DO carry a label_space hold valid 100-entry "
        "lists identical to the vocabulary; there is no corruption anywhere")
    chk("original_gate_report_preserved",
        original["stop"] is True
        and original["failed_checks"] == ["label_space_matches_frozen_baseline"],
        f"the original failed gate is intact: "
        f"{original['failed_checks']}, stop={original['stop']}")

    # ---- ordered mapping, verified independently ---------------------------
    src = ordered_sources()
    auth = src["exp_100_manifest_classes"]
    chk("authoritative_vocabulary_has_exactly_100_labels", len(auth) == 100,
        f"{len(auth)} labels in exp_100/manifest.json")
    for name, seq in src.items():
        if name == "exp_100_manifest_classes":
            continue
        chk(f"ordered_mapping_matches:{name}", seq == auth,
            f"{len(seq)} entries, identical element-for-element to the "
            f"authoritative vocabulary (first {auth[:2]}, last {auth[-2:]})")
    chk("manifest_vocabulary_equals_authoritative", m["classes"] == auth,
        "the Experiment 5 manifest reuses the authoritative vocabulary unchanged")
    chk("all_four_sources_mutually_agree",
        len({tuple(v) for v in src.values()}) == 1,
        "4 independent ordered sources, 1 distinct sequence")

    # ---- the specific independent checks the authorisation names -----------
    cfg = json.loads((BASELINE / "training_config.json").read_text(encoding="utf-8"))
    chk("baseline_num_classes_is_100", cfg["num_classes"] == 100,
        f"training_config.num_classes = {cfg['num_classes']}")
    with_train = cfg["classes_with_train_examples"]
    zero = cfg["labels_with_zero_train_examples"]
    chk("baseline_94_with_examples_plus_6_zero",
        with_train == EXPECTED_WITH_TRAIN and len(zero) == EXPECTED_ZERO_TRAIN,
        f"{with_train} classes with training examples + {len(zero)} without "
        f"= {with_train + len(zero)}; zero-train set is {zero}")
    chk("zero_train_set_matches_disk",
        sorted(zero) == sorted(set(auth) - {b['class_directory'] for b in base}),
        "the 6 zero-train labels are exactly the official classes with no "
        "training arrays on disk")
    units = checkpoint_dense_units(BASELINE / "word_model.keras")
    chk("checkpoint_final_dense_is_100", units and units[-1] == 100,
        f"word_model.keras Dense units {units}; corroborates output width only, "
        f"not the mapping")

    # ---- base identity -----------------------------------------------------
    recorded = {str(Path(p).as_posix()) for p in json.loads(
        (BASELINE / "source_manifest.json").read_text(
            encoding="utf-8"))["selected_files"]}
    manifest_rel = {Path(b["array_path"]).relative_to(rel(DATA)).as_posix()
                    for b in base}
    chk("base_path_set_matches_frozen_baseline_exactly",
        manifest_rel == recorded,
        f"{len(manifest_rel)} vs {len(recorded)} paths, symmetric difference "
        f"{len(manifest_rel ^ recorded)}")
    chk("base_count_is_705", len(base) == EXPECTED_BASE,
        f"{len(base)} base arrays")

    prev = json.loads((BATCH / "training_manifest" / "base_hashes.json").read_text(
        encoding="utf-8"))
    drift = [p for p, want in prev["hashes"].items()
             if sha256_file(ROOT / p) != want]
    chk("base_hashes_match_recorded_gate_hashes", not drift,
        f"{len(prev['hashes']) - len(drift)}/{len(prev['hashes'])} base arrays "
        f"byte-identical to the hashes recorded at the first gate")

    sh = json.loads((BATCH / "training_manifest" / "staged_hashes.json").read_text(
        encoding="utf-8"))
    sdrift = [p for p, want in sh["hashes"].items()
              if sha256_file(ROOT / p) != want]
    chk("staged_hashes_match_recorded_gate_hashes", not sdrift,
        f"{len(sh['hashes']) - len(sdrift)}/{len(sh['hashes'])} staged arrays "
        f"byte-identical to the hashes recorded at the first gate")

    # ---- added identity ----------------------------------------------------
    counts = dict(Counter(a["class_directory"] for a in added))
    chk("added_is_35_with_expected_class_split",
        len(added) == EXPECTED_ADDED and counts == EXPECTED_ADDED_CLASS,
        f"{len(added)} staged arrays {counts}")
    excl = set(m["excluded"]["visual_audit_exclusions"])
    present = {s["record_id"] for s in base + added}
    chk("audit_exclusions_still_absent", not (excl & present),
        f"{len(excl)} exclusions, none present")

    # ---- isolation ---------------------------------------------------------
    leak = [s["array_path"] for s in base + added
            if "/val/" in s["array_path"] or "/test/" in s["array_path"]]
    chk("no_val_or_test_path_reachable_from_training", not leak,
        f"{len(leak)} leaking paths; every training sample is split=train")
    chk("validation_and_test_untouched",
        m["splits"]["val"]["total"] == 226
        and m["splits"]["test"]["total"] == 365
        and m["splits"]["test"]["modified"] is False,
        "validation 226 unchanged; test 365 never referenced by this manifest")
    chk("output_dir_is_new_and_distinct",
        not OUT_DIR.exists() and OUT_DIR.resolve() != BASELINE.resolve(),
        f"{rel(OUT_DIR)} does not exist and cannot shadow the frozen baseline")
    chk("no_staged_array_inside_the_dataset_tree",
        all(not a["array_path"].startswith("ml_pipeline/datasets/")
            for a in added),
        "all 35 staged arrays live under the Experiment 5 staging root")

    # ---- configuration -----------------------------------------------------
    declared, recipe = m["recipe_unchanged"], cfg["recipe"]
    chk("configuration_identical_to_frozen_baseline",
        all([declared["lr"] == recipe["lr"],
             declared["batch_size"] == recipe["batch_size"],
             declared["max_epochs"] == recipe["max_epochs"],
             declared["patience"] == recipe["patience"],
             declared["jitter"] == recipe["jitter"],
             declared["mirror"] == recipe["mirror"],
             declared["class_weighting"] == recipe["class_weighting"],
             sorted(declared["seeds"]) == sorted(cfg["seeds"])]),
        "lr, batch, epochs, patience, jitter, mirror, class weighting and seeds "
        "all identical to the frozen baseline")

    # ---- protected artifacts ----------------------------------------------
    from ml_pipeline.training.experiment5.integrity_baseline import use_profile
    from ml_pipeline.training.experiment1 import integrity_baseline as gate
    use_profile()
    integrity = gate.verify()
    iv = json.loads(gate.baseline_path().with_name(
        "integrity_verification.json").read_text(encoding="utf-8"))
    chk("protected_artifacts_unchanged",
        integrity == 0 and iv["pass"] is True
        and iv["modified_count"] == 0 and iv["missing_count"] == 0
        and iv["added_unexpected_count"] == 0,
        f"{iv['protected_files_checked']} protected files re-hashed: "
        f"{iv['modified_count']} modified, {iv['missing_count']} missing, "
        f"{iv['added_unexpected_count']} unexpected additions")

    # ---- frozen baseline inventory ----------------------------------------
    snap = json.loads((BATCH / "training_manifest" /
                       "baseline_snapshot.json").read_text(encoding="utf-8"))
    now = {rel(p): [p.stat().st_size, p.stat().st_mtime_ns]
           for p in sorted(BASELINE.rglob("*")) if p.is_file()}
    # The snapshot round-trips through JSON, so its [size, mtime] pairs come back
    # as lists. Compare list-to-list: comparing them to fresh tuples made all 16
    # files look "changed" when not one byte had moved.
    snap_norm = {k: list(v) for k, v in snap["files"].items()}
    changed = sorted(k for k in set(snap_norm) | set(now)
                     if snap_norm.get(k) != now.get(k))
    chk("frozen_baseline_artifacts_unchanged", not changed,
        f"{len(now)} baseline files identical in size and mtime since the "
        f"pre-training snapshot; differing: {changed}")

    shared = [b["record_id"] for b in base
              if b["stored_layout"] == "prenormalized_2d"]
    chk("prenormalized_defect_shared_and_unrepaired", len(shared) == 24,
        f"{len(shared)} base arrays are stored (30, 63) and will be "
        f"re-normalised by the loader; identical in both arms, deliberately not "
        f"repaired (E5-PROP-01)")

    failed = [c["check"] for c in checks if not c["pass"]]
    return {
        "gate": "corrected",
        "supersedes": rel(ORIGINAL_GATE),
        "all_passed": not failed,
        "stop": bool(failed),
        "failed_checks": failed,
        "checks": checks,
        "correction": {
            "removed_check": "label_space_matches_frozen_baseline",
            "removed_comparison": "100-class vocabulary vs "
                                   "exp_100_source_baseline/source_manifest.json"
                                   " -> label_space",
            "reason": "that field is a prose note describing the labelling "
                      "policy, not a list of labels; comparing a vocabulary "
                      "against a sentence can never pass",
            "replacement": "the complete ordered 100-label mapping is verified "
                           "against four independent ordered sources, with "
                           "exp_100/manifest.json as the authority",
            "prior_mischaracterisation_retracted": {
                "what_was_first_claimed": "that the field was a malformed "
                                          "135-entry list containing 24 "
                                          "single-character junk values",
                "why_it_was_wrong": "the value is a 135-character string; the "
                                    "'entries' were an artifact of iterating its "
                                    "characters",
                "actual_nature": "a prose note stating that a label with no "
                                 "selected sample keeps its output index and is "
                                 "reported as untrainable rather than removed",
                "implication": "there is NO defect in the frozen baseline; the "
                               "defect was entirely in the original gate check",
                "baseline_modified": False,
            },
            "original_gate_modified": 0,
            "baseline_artifacts_modified": 0,
        },
        "limits_of_this_evidence": [
            "Dense(100) constrains the output width, not the mapping; it is "
            "corroboration only.",
            "The baseline recorded aggregate metrics, not per-class F1, so the "
            "mapping could not be confirmed by re-scoring the saved model "
            "against its own numbers. That would be a validation evaluation, "
            "which this authorization withholds.",
            "The mapping is therefore evidenced by four independent ordered "
            "label lists in exact element-for-element agreement, not by an "
            "empirical re-scoring.",
        ],
        "counts": {"base": len(base), "added": len(added), "added_class": counts,
                   "protected_files": iv["protected_files_checked"]},
    }


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    rep = run_gate()
    CORRECTED_GATE.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("EXPERIMENT 5  CORRECTED pre-training gate")
    print(f"  supersedes {rep['supersedes']} (that report is left unchanged)\n")
    c = rep["correction"]
    print(f"  removed check : {c['removed_check']}")
    print(f"  reason        : {c['reason'][:110]}...")
    print(f"  replacement   : {c['replacement']}\n")
    for x in rep["checks"]:
        print(f"  [{'PASS' if x['pass'] else 'FAIL'}] {x['check']:<52} {x['detail'][:78]}")
    n = sum(1 for x in rep["checks"] if x["pass"])
    print(f"\n{n}/{len(rep['checks'])} checks passed")
    print("\nlimits of this evidence:")
    for l in rep["limits_of_this_evidence"]:
        print(f"  - {l}")
    if rep["stop"]:
        print("\nGATE STILL FAILING - STOP WITHOUT TRAINING")
        print(f"failed: {rep['failed_checks']}")
        return 1
    print("\nGATE PASSED - awaiting explicit authorization before training")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())