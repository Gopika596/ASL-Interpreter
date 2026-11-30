"""Experiment 5 augmented training: fairness, log preservation, confinement.

The comparison is only interpretable if the two arms differ by exactly the 35
added samples, the frozen configuration was used unchanged, and nothing outside
the isolated output directory moved. These tests pin that, plus the requirement
that failed runs stay in the log rather than being quietly dropped.
"""
import json
from pathlib import Path

import pytest

from ml_pipeline.training.experiment1 import train_baseline as tb
from ml_pipeline.training.experiment5 import train_augmented as ta

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = REPO / "ml_pipeline" / "models" / "exp_100_augmented"
FROZEN = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
RESULTS = OUT / "training_results.json"
LOG = OUT / "experiment_log.jsonl"
FAILED_LOG = OUT / "experiment_log_attempt1_failed.jsonl"
needs_run = pytest.mark.skipif(not RESULTS.is_file(), reason="training not run")


@pytest.fixture(scope="module")
def r():
    return json.loads(RESULTS.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Nothing reimplemented                                                        #
# --------------------------------------------------------------------------- #
class TestImportsNotCopies:
    @pytest.mark.parametrize("name", ["Recipe", "recipe_from_prior", "build",
                                      "class_weights", "ValF1",
                                      "save_checkpoint", "file_sha256"])
    def test_reused_objects_are_the_production_ones(self, name):
        """A retyped copy could drift from the frozen baseline; an import cannot."""
        import inspect
        src = inspect.getsource(ta)
        assert f"class {name}" not in src, f"{name} is redefined here"
        assert f"def {name}" not in src, f"{name} is redefined here"

    def test_trainer_uses_the_production_recipe(self, r):
        recipe = tb.recipe_from_prior()
        for key, want in recipe.__annotations__.items():
            assert r["recipe"][key] == getattr(recipe, key), key

    def test_recipe_equals_the_frozen_baseline_config(self, r):
        frozen = json.loads((FROZEN / "training_config.json").read_text(
            encoding="utf-8"))["recipe"]
        for key in ("lr", "batch_size", "max_epochs", "patience", "jitter",
                    "mirror", "class_weighting"):
            assert r["recipe"][key] == frozen[key], key

    def test_preprocessing_comes_from_production(self, r):
        """The arrays must be built by the production preprocessing functions."""
        import ast
        import inspect
        from ml_pipeline.training.experiment5 import prepare_training_manifest as p
        src = inspect.getsource(p)
        assert "normalize_sequence" in src and "pad_sequence" in src
        defined = {n.name for n in ast.walk(ast.parse(src))
                   if isinstance(n, ast.FunctionDef)}
        assert "normalize_sequence" not in defined, "preprocessing was reimplemented"
        assert "pad_sequence" not in defined, "padding was reimplemented"


# --------------------------------------------------------------------------- #
# Arms differ by exactly the 35 samples                                        #
# --------------------------------------------------------------------------- #
@needs_run
class TestArmFairness:
    def test_both_arms_completed_every_seed(self, r):
        assert r["all_runs_completed"] is True
        for arm in ("baseline", "augmented"):
            assert len(r["per_arm"][arm]) == 2

    def test_training_sizes_differ_by_exactly_35(self, r):
        b = {x["train_samples"] for x in r["per_arm"]["baseline"]}
        a = {x["train_samples"] for x in r["per_arm"]["augmented"]}
        assert b == {705}
        assert a == {740}
        assert a.pop() - b.pop() == 35

    def test_both_arms_share_one_validation_scope(self, r):
        assert {x["classes_with_val_support"] for x in
                r["per_arm"]["baseline"]} == {r["selection_scope_classes"]}
        assert {x["classes_with_val_support"] for x in
                r["per_arm"]["augmented"]} == {r["selection_scope_classes"]}
        assert r["selection_scope_classes"] == 69

    def test_seeds_are_42_and_7_in_both_arms(self, r):
        assert sorted(r["seeds"]) == [7, 42]
        for arm in ("baseline", "augmented"):
            assert sorted(x["seed"] for x in r["per_arm"][arm]) == [7, 42]

    def test_model_size_identical_across_arms(self, r):
        """Same architecture, so any difference comes from data alone."""
        params = {x["params"] for arm in ("baseline", "augmented")
                  for x in r["per_arm"][arm]}
        assert len(params) == 1, params

    def test_baseline_arm_reproduces_the_frozen_baseline(self, r):
        """The strongest check that the recipe and data pipeline are faithful."""
        frozen = json.loads((FROZEN / "validation_metrics.json").read_text(
            encoding="utf-8"))["per_seed"]
        by = {x["seed"]: x for x in frozen}
        for row in r["per_arm"]["baseline"]:
            assert row["val_macro_f1_measurable"] == \
                by[row["seed"]]["val_macro_f1_measurable"]
            assert row["val_accuracy_all_classes"] == \
                by[row["seed"]]["val_accuracy_all_classes"]


# --------------------------------------------------------------------------- #
# Log preserves failures                                                       #
# --------------------------------------------------------------------------- #
@needs_run
class TestExperimentLog:
    def test_log_holds_every_run_of_the_successful_attempt(self, r):
        rows = [json.loads(l) for l in LOG.read_text(
            encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 4
        assert {(x["arm"], x["seed"]) for x in rows} == {
            ("baseline", 42), ("baseline", 7), ("augmented", 42), ("augmented", 7)}

    def test_the_failed_first_attempt_is_preserved(self):
        assert FAILED_LOG.is_file(), "the discarded attempt was deleted"
        rows = [json.loads(l) for l in FAILED_LOG.read_text(
            encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == 4
        assert all(x["status"] == "failed" for x in rows)
        assert all("ImportError" in x["error"] for x in rows)
        assert all(x["discarded"] is True for x in rows)
        assert all(x["discard_reason"] for x in rows)

    def test_failed_attempt_produced_no_checkpoints(self):
        """A run that failed on an import must not have left a model behind."""
        rows = [json.loads(l) for l in FAILED_LOG.read_text(
            encoding="utf-8").splitlines() if l.strip()]
        assert all("checkpoint" not in x for x in rows)

    def test_every_completed_run_records_a_checkpoint_hash(self, r):
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                assert len(row["checkpoint_sha256"]) == 64, row["seed"]
                assert row["checkpoint_bytes"] > 0


# --------------------------------------------------------------------------- #
# Confinement                                                                  #
# --------------------------------------------------------------------------- #
@needs_run
class TestConfinement:
    def test_no_test_split_was_read(self, r):
        assert r["test_split_read"] is False

    def test_trainer_only_ever_loads_validation(self):
        import inspect
        src = inspect.getsource(ta)
        assert '"val"' in src
        assert '"test"' not in src

    def test_checkpoints_are_all_inside_the_isolated_output(self):
        ck = sorted((OUT / "checkpoints").glob("*.keras"))
        assert len(ck) == 4
        assert all(p.resolve().is_relative_to(OUT.resolve()) for p in ck)

    def test_frozen_baseline_checkpoints_were_not_touched(self):
        for name in ("official-only_s42.keras", "official-only_s7.keras"):
            assert (FROZEN / "checkpoints" / name).is_file()
        assert not list(OUT.glob("*.keras"))

    def test_results_declare_no_dataset_writes(self, r):
        assert r["dataset_files_written"] == 0
        assert r["baseline_modified"] is False

    def test_outputs_are_confined_to_the_output_directory(self):
        allowed = {"experiment_log.jsonl", "experiment_log_attempt1_failed.jsonl",
                   "training_results.json"}
        for p in OUT.rglob("*"):
            if p.is_file():
                assert p.name in allowed or p.parent.name == "checkpoints", p


# --------------------------------------------------------------------------- #
# Reported metrics                                                             #
# --------------------------------------------------------------------------- #
@needs_run
class TestReportedMetrics:
    @pytest.mark.parametrize("arm", ["baseline", "augmented"])
    def test_every_run_reports_the_required_metrics(self, r, arm):
        for row in r["per_arm"][arm]:
            for k in ("val_accuracy_all_classes", "val_macro_f1_measurable",
                      "val_macro_f1_all_labels", "val_weighted_f1_all_labels",
                      "train_accuracy", "generalization_gap",
                      "classes_never_predicted", "per_class_val"):
                assert k in row, k
            assert row["status"] == "completed"

    def test_per_class_val_covers_all_100_labels(self, r):
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                assert len(row["per_class_val"]) == 100

    def test_generalization_gap_is_train_minus_val(self, r):
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                assert row["generalization_gap"] == pytest.approx(
                    row["train_accuracy"] - row["val_accuracy_all_classes"],
                    abs=1e-4)

    def test_water_and_who_are_reported_with_their_support(self, r):
        """Both target classes must carry their true validation support, which is
        the whole reason their F1 cannot be read as a result."""
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                assert row["water"]["support"] == 1
                assert row["who"]["support"] == 0

    def test_never_predicted_lists_name_real_classes(self, r):
        vocab = set(json.loads((DATA / "manifest.json").read_text(
            encoding="utf-8"))["classes"])
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                assert set(row["classes_never_predicted"]) <= vocab
                assert row["classes_never_predicted_count"] == \
                    len(row["classes_never_predicted"])

    def test_per_class_f1_is_zero_when_nothing_predicted(self, r):
        for arm in ("baseline", "augmented"):
            for row in r["per_arm"][arm]:
                for g, v in row["per_class_val"].items():
                    if v["support"] > 0 and v["predicted"] == 0:
                        assert v["f1"] == 0.0, g