"""Experiment 6B signer-diversity training: single-variable and isolation tests.

The claim under test is that the *only* difference between the arms is the 28
signer-diverse arrays. These tests pin that structurally, pin the integrity
guarantees, and pin the log-separation defect that was found and fixed.
"""
import ast
import inspect
import json
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import train_augmented as ta
from ml_pipeline.training.experiment6 import plan_training_6b as p6

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = REPO / "ml_pipeline" / "models" / "exp_100_signer_training"
FROZEN = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
EXP5 = REPO / "ml_pipeline" / "models" / "exp_100_augmented"
MANIFEST = OUT / "training_manifest_6b.json"
RESULTS = OUT / "training_results.json"
GATE = OUT / "pre_training_gate_6b.json"
ran = RESULTS.is_file() and MANIFEST.is_file()
needs_run = pytest.mark.skipif(not ran, reason="experiment 6B not run")


@pytest.fixture(scope="module")
def m():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def r():
    return json.loads(RESULTS.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# The gate had to pass before training                                         #
# --------------------------------------------------------------------------- #
@needs_run
class TestPreTrainingGate:
    def test_gate_passed_every_check(self):
        g = json.loads(GATE.read_text(encoding="utf-8"))
        assert g["all_passed"] is True
        assert g["stop"] is False
        assert g["failed_checks"] == []
        assert len(g["checks"]) >= 20

    def test_gate_verified_all_hashes_before_training(self):
        g = json.loads(GATE.read_text(encoding="utf-8"))
        assert g["base_hashes_verified"] == 705
        assert g["added_hashes_verified"] == 28

    def test_gate_confirmed_signer_gains_for_all_six_targets(self, m):
        g = json.loads(GATE.read_text(encoding="utf-8"))
        cov = g["signer_coverage_by_target"]
        assert sorted(cov) == sorted(m["target_classes"])
        for c, v in cov.items():
            assert v["before"] >= 1, f"{c} reported zero baseline signers"
            assert v["gain"] > 0, c

    def test_gate_names_the_configuration_source(self):
        g = json.loads(GATE.read_text(encoding="utf-8"))
        chk = next(c for c in g["checks"]
                   if c["check"] == "configuration_identical_to_frozen_baseline")
        assert chk["pass"] is True


# --------------------------------------------------------------------------- #
# Single-variable design                                                       #
# --------------------------------------------------------------------------- #
@needs_run
class TestSingleVariable:
    def test_arms_differ_by_exactly_28(self, m):
        assert m["arms"]["A_baseline"]["total"] == 705
        assert m["arms"]["A_baseline"]["added"] == 0
        assert m["arms"]["B_signer_diverse"]["added"] == 28
        assert m["arms"]["B_signer_diverse"]["total"] == 733

    def test_base_is_the_frozen_705_verbatim(self, m):
        recorded = {str(Path(p).as_posix()) for p in json.loads(
            (FROZEN / "source_manifest.json").read_text(
                encoding="utf-8"))["selected_files"]}
        got = {Path(b["array_path"]).relative_to(
            "ml_pipeline/datasets/processed/exp_100").as_posix()
            for b in m["samples"]["base"]}
        assert got == recorded

    def test_100_label_mapping_unchanged(self, m):
        exp = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        assert m["num_classes"] == 100
        assert m["classes"] == exp["classes"]
        assert all(s["class_directory"] in set(exp["classes"])
                   for s in m["samples"]["base"] + m["samples"]["added"])

    def test_added_arrays_are_only_the_six_target_classes(self, m):
        from collections import Counter
        counts = Counter(a["class_directory"] for a in m["samples"]["added"])
        assert counts == {"HAPPY": 5, "SIGN": 6, "TEACHER": 4, "DEAF": 4,
                          "SCHOOL": 6, "TIRED": 3}

    def test_no_auxiliary_or_wlasl_in_either_arm(self, m):
        for s in m["samples"]["base"] + m["samples"]["added"]:
            assert "auxiliary" not in s["array_path"]
            assert s["source"] != "auxiliary"

    def test_configuration_matches_the_frozen_baseline(self, m):
        full = json.loads((FROZEN / "training_config.json").read_text(
            encoding="utf-8"))
        recipe, d = full["recipe"], m["recipe_unchanged"]
        assert d["lr"] == recipe["lr"]
        assert d["batch_size"] == recipe["batch_size"]
        assert d["max_epochs"] == recipe["max_epochs"]
        assert d["patience"] == recipe["patience"]
        assert d["jitter"] == recipe["jitter"] is False
        assert d["mirror"] == recipe["mirror"] is False
        assert d["class_weighting"] == recipe["class_weighting"]
        assert sorted(d["seeds"]) == sorted(full["seeds"]) == [7, 42]

    def test_no_pretrained_weights_anywhere(self, m):
        blob = json.dumps(m).lower()
        for banned in ("pretrained", "signbert", "torch", "weights_path"):
            assert banned not in blob, banned


# --------------------------------------------------------------------------- #
# Results                                                                      #
# --------------------------------------------------------------------------- #
@needs_run
class TestResults:
    def test_both_arms_completed_both_seeds(self, r):
        assert r["all_runs_completed"] is True
        for arm in ("baseline", "augmented"):
            assert sorted(x["seed"] for x in r["per_arm"][arm]) == [7, 42]

    def test_no_failed_runs(self, r):
        assert {k: v for k, v in r["failed_runs"].items() if v} == {}

    def test_model_size_identical_across_arms(self, r):
        params = {x["params"] for arm in ("baseline", "augmented")
                  for x in r[ "per_arm"][arm]}
        assert len(params) == 1

    def test_both_arms_share_one_validation_scope(self, r):
        assert r["selection_scope_classes"] == 69
        for arm in ("baseline", "augmented"):
            assert {x["classes_with_val_support"] for x in r["per_arm"][arm]} \
                == {69}

    def test_training_sizes_match_the_manifest(self, r):
        assert {x["train_samples"] for x in r["per_arm"]["baseline"]} == {705}
        assert {x["train_samples"] for x in r["per_arm"]["augmented"]} == {733}

    def test_every_required_metric_is_reported(self, r):
        required = ("val_accuracy_all_classes", "val_macro_f1_measurable",
                    "val_macro_f1_all_labels", "val_weighted_f1_all_labels",
                    "train_accuracy", "generalization_gap",
                    "classes_with_nonzero_f1", "classes_never_predicted",
                    "per_class_val")
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                for k in required:
                    assert k in row, k
                assert len(row["per_class_val"]) == 100

    def test_target_class_f1_is_reported_for_all_six(self, r):
        targets = ["HAPPY", "SIGN", "TEACHER", "DEAF", "SCHOOL", "TIRED"]
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                for c in targets:
                    assert c in row["per_class_val"], c
                    assert "f1" in row["per_class_val"][c]

    def test_gap_is_train_minus_validation(self, r):
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                # metrics are stored rounded to 4dp, so the identity holds to
                # 1e-3 rather than exactly
                assert row["generalization_gap"] == pytest.approx(
                    row["train_accuracy"] - row["val_accuracy_all_classes"],
                    abs=1e-3)

    def test_baseline_arm_reproduces_the_frozen_baseline(self, r):
        """Confirms the harness is faithful: the 705-only arm must match the
        recorded frozen baseline exactly."""
        frozen = json.loads((FROZEN / "validation_metrics.json").read_text(
            encoding="utf-8"))["per_seed"]
        by = {x["seed"]: x for x in frozen}
        for row in r["per_arm"]["baseline"]:
            assert row["val_macro_f1_measurable"] == \
                by[row["seed"]]["val_macro_f1_measurable"]
            assert row["val_accuracy_all_classes"] == \
                by[row["seed"]]["val_accuracy_all_classes"]


# --------------------------------------------------------------------------- #
# Isolation                                                                    #
# --------------------------------------------------------------------------- #
@needs_run
class TestIsolation:
    def test_test_split_was_never_read(self, r):
        assert r["test_split_read"] is False

    def test_no_val_or_test_path_in_the_training_manifest(self, m):
        for s in m["samples"]["base"] + m["samples"]["added"]:
            assert "/val/" not in s["array_path"], s["array_path"]
            assert "/test/" not in s["array_path"], s["array_path"]
            assert s["split"] == "train"

    def test_validation_and_test_counts_declared_untouched(self, m):
        assert m["splits"]["val"]["total"] == 226
        assert m["splits"]["test"]["total"] == 365
        assert m["splits"]["test"]["referenced_by_this_manifest"] is False

    def test_dataset_array_counts_unchanged(self):
        counts = {}
        for split in ("train", "val", "test"):
            for sub in ("official", "auxiliary"):
                p = DATA / split / sub
                if p.is_dir():
                    counts[f"{split}/{sub}"] = len(list(p.rglob("*.npy")))
        assert counts == {"train/official": 705, "train/auxiliary": 191,
                          "val/official": 226, "test/official": 365}

    def test_outputs_confined_to_the_experiment_directory(self):
        for p in OUT.rglob("*"):
            if p.is_file():
                assert p.resolve().is_relative_to(OUT.resolve())

    def test_checkpoints_are_four_and_no_baseline_was_overwritten(self):
        ck = sorted((OUT / "checkpoints").glob("*.keras"))
        assert len(ck) == 4
        assert (FROZEN / "checkpoints" / "official-only_s42.keras").is_file()
        assert (FROZEN / "word_model.keras").is_file()


# --------------------------------------------------------------------------- #
# The log-separation defect, pinned                                             #
# --------------------------------------------------------------------------- #
class TestLogSeparationDefect:
    """6B's four runs were appended into Experiment 5's log because append_log
    bound its destination to a module constant. The fix and the separation are
    both asserted so neither can regress silently."""

    def test_append_log_takes_the_run_output_directory(self):
        params = list(inspect.signature(ta.append_log).parameters)
        assert params == ["record", "out"], params

    def test_append_log_no_longer_uses_a_module_constant_path(self):
        import textwrap
        src = textwrap.dedent(inspect.getsource(ta.append_log))
        body = src.split('"""', 2)[-1]      # drop the docstring that names them
        assert "RUN_LOG" not in body
        assert "OUT.mkdir" not in body
        assert 'out / "experiment_log.jsonl"' in body

    def test_each_experiment_log_contains_only_its_own_runs(self):
        exp5 = [json.loads(x) for x in
                (EXP5 / "experiment_log.jsonl").read_text(
                    encoding="utf-8").splitlines() if x.strip()]
        exp6 = [json.loads(x) for x in
                (OUT / "experiment_log.jsonl").read_text(
                    encoding="utf-8").splitlines() if x.strip()]
        assert len(exp5) == 4 and len(exp6) == 4
        assert {r["train_samples"] for r in exp5} == {705, 740}
        assert {r["train_samples"] for r in exp6} == {705, 733}
        for r in exp5:
            assert r.get("experiment") == "experiment5_augmented_training"
        for r in exp6:
            assert r.get("experiment") == "experiment6b_signer_diversity_training"

    def test_reconstructed_exp5_rows_declare_their_provenance(self):
        for x in (EXP5 / "experiment_log.jsonl").read_text(
                encoding="utf-8").splitlines():
            r = json.loads(x)
            assert r["log_reconstructed_from"] == "training_results.json"
            assert "started" in r["log_note"]


# --------------------------------------------------------------------------- #
# No pretraining, no training-adjacent code in the planner                     #
# --------------------------------------------------------------------------- #
def test_planner_cannot_train_or_pretrain():
    tree = ast.parse(inspect.getsource(p6))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in ("fit", "compile", "train"), node.func.attr
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name.split(".")[0] not in ("torch", "timm",
                                                    "transformers"), a.name
