"""Experiment 5 corrected pre-training gate: correction-scope and evidence tests.

The gate exists to stop training when identity cannot be established. These tests
pin the two things that matter: the correction stayed inside its authorized
scope, and the ordered label mapping is actually evidenced rather than asserted.
"""
import json
import zipfile
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import pre_training_gate_corrected as g

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BASELINE = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_augmented"
TM = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1" \
    / "training_manifest"
ORIGINAL = TM / "pre_training_gate.json"
CORRECTED = TM / "pre_training_gate_corrected.json"
needs_reports = pytest.mark.skipif(not (ORIGINAL.is_file() and CORRECTED.is_file()),
                                   reason="gate reports not present")


# --------------------------------------------------------------------------- #
# The field the original gate misread                                          #
# --------------------------------------------------------------------------- #
class TestNoteFieldNotAList:
    def test_source_manifest_label_space_is_prose(self):
        """It is a 135-character sentence, not a 135-entry list.

        An earlier version of this work read it as a corrupt list and reported
        "24 junk entries". Those were characters of the sentence.
        """
        ls = json.loads((BASELINE / "source_manifest.json").read_text(
            encoding="utf-8"))["label_space"]
        assert isinstance(ls, str)
        assert len(ls) == 135
        assert ls.startswith("manifest declared vocabulary")

    def test_the_note_states_the_index_retention_policy(self):
        ls = json.loads((BASELINE / "source_manifest.json").read_text(
            encoding="utf-8"))["label_space"]
        assert "keeps its output index" in ls
        assert "reported as untrainable rather than removed" in ls

    def test_the_baseline_artifacts_are_not_corrupt(self):
        """The two files that do carry a label_space hold valid 100-entry lists."""
        real = list(json.loads((DATA / "manifest.json").read_text(
            encoding="utf-8"))["classes"])
        ev = json.loads((BASELINE / "evaluation_results.json").read_text(
            encoding="utf-8"))["label_space"]
        fc = json.loads((BASELINE / "frozen_candidate.json").read_text(
            encoding="utf-8"))["label_space"]
        assert ev == real
        assert fc == real

    def test_the_correction_retracted_the_mischaracterisation(self):
        c = json.loads(CORRECTED.read_text(encoding="utf-8"))["correction"]
        r = c["prior_mischaracterisation_retracted"]
        assert "malformed" in r["what_was_first_claimed"]
        assert "iterating its" in r["why_it_was_wrong"]
        assert "NO defect in the frozen baseline" in r["implication"]
        assert r["baseline_modified"] is False

    def test_gate_recorded_the_prose_finding_as_a_check(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        names = {c["check"] for c in rep["checks"]}
        assert "note_field_identified_as_prose_not_a_label_list" in names
        assert "note_field_corroborates_the_index_retention_policy" in names
        assert "baseline_has_no_malformed_label_space" in names

    def test_the_frozen_source_manifest_was_not_modified(self):
        raw = (BASELINE / "source_manifest.json").read_text(encoding="utf-8")
        assert json.loads(raw)["label_space"].startswith("manifest declared")
        assert json.loads(raw)["num_classes"] == 100


# --------------------------------------------------------------------------- #
# Correction scope                                                             #
# --------------------------------------------------------------------------- #
@needs_reports
class TestCorrectionScope:
    def test_original_failed_gate_report_is_untouched(self):
        rep = json.loads(ORIGINAL.read_text(encoding="utf-8"))
        assert rep["stop"] is True
        assert rep["failed_checks"] == ["label_space_matches_frozen_baseline"]
        assert rep["all_passed"] is False

    def test_corrected_gate_names_the_report_it_supersedes(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        assert rep["supersedes"].endswith("pre_training_gate.json")
        assert rep["gate"] == "corrected"

    def test_correction_removed_exactly_the_invalid_check(self):
        c = json.loads(CORRECTED.read_text(encoding="utf-8"))["correction"]
        assert c["removed_check"] == "label_space_matches_frozen_baseline"
        assert "label_space" in c["removed_comparison"]
        assert "prose note" in c["reason"]
        assert "four independent" in c["replacement"]

    def test_no_baseline_or_original_artifact_was_modified(self):
        c = json.loads(CORRECTED.read_text(encoding="utf-8"))["correction"]
        assert c["baseline_artifacts_modified"] == 0
        assert c["original_gate_modified"] == 0

    def test_corrected_gate_passes_every_check(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        assert rep["all_passed"] is True
        assert rep["stop"] is False
        assert rep["failed_checks"] == []
        assert len(rep["checks"]) >= 20


# --------------------------------------------------------------------------- #
# Ordered mapping evidence                                                      #
# --------------------------------------------------------------------------- #
@needs_reports
class TestOrderedLabelMapping:
    def test_four_independent_sources_agree_element_for_element(self):
        src = g.ordered_sources()
        assert len(src) == 4
        assert len({tuple(v) for v in src.values()}) == 1

    def test_each_baseline_source_is_itself_100_entries(self):
        src = g.ordered_sources()
        for name, seq in src.items():
            assert len(seq) == 100, name
            assert seq == sorted(seq), f"{name} is not in vocabulary order"

    def test_gate_records_a_check_per_independent_source(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        names = {c["check"] for c in rep["checks"] if
                 c["check"].startswith("ordered_mapping_matches:")}
        assert names == {
            "ordered_mapping_matches:baseline_evaluation_results_label_space",
            "ordered_mapping_matches:baseline_frozen_candidate_label_space",
            "ordered_mapping_matches:baseline_word_labels_json"}

    def test_exp100_manifest_is_the_declared_authority(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        assert "exp_100/manifest.json" in rep["correction"]["replacement"]
        chk = next(c for c in rep["checks"]
                   if c["check"] == "authoritative_vocabulary_has_exactly_100_labels")
        assert "exp_100/manifest.json" in chk["detail"]

    def test_dense100_is_recorded_as_corroboration_only(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        chk = next(c for c in rep["checks"]
                   if c["check"] == "checkpoint_final_dense_is_100")
        assert "not the mapping" in chk["detail"]
        assert any("corroboration only" in l
                   for l in rep["limits_of_this_evidence"])

    def test_checkpoint_really_has_100_dense_units(self):
        units = g.checkpoint_dense_units(BASELINE / "word_model.keras")
        assert units and units[-1] == 100

    def test_limitations_are_recorded_not_glossed(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        joined = " ".join(rep["limits_of_this_evidence"]).lower()
        assert "per-class f1" in joined
        assert "withholds" in joined
        assert "not by an" in joined

    def test_94_plus_6_equals_100_and_matches_disk(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        cfg = json.loads((BASELINE / "training_config.json").read_text(
            encoding="utf-8"))
        chk = next(c for c in rep["checks"]
                   if c["check"] == "baseline_94_with_examples_plus_6_zero")
        assert cfg["classes_with_train_examples"] + \
            len(cfg["labels_with_zero_train_examples"]) == 100
        assert "= 100" in chk["detail"]


# --------------------------------------------------------------------------- #
# Identity, isolation, integrity                                                #
# --------------------------------------------------------------------------- #
@needs_reports
class TestIdentityAndIsolation:
    def test_base_and_staged_hashes_match_the_first_gate(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        by = {c["check"]: c for c in rep["checks"]}
        assert by["base_hashes_match_recorded_gate_hashes"]["pass"] is True
        assert "705/705" in by["base_hashes_match_recorded_gate_hashes"]["detail"]
        assert by["staged_hashes_match_recorded_gate_hashes"]["pass"] is True
        assert "35/35" in by["staged_hashes_match_recorded_gate_hashes"]["detail"]

    def test_base_path_set_matches_exactly(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        chk = next(c for c in rep["checks"]
                   if c["check"] == "base_path_set_matches_frozen_baseline_exactly")
        assert "symmetric difference 0" in chk["detail"]

    def test_no_val_or_test_reachable_and_counts_untouched(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        by = {c["check"]: c for c in rep["checks"]}
        assert by["no_val_or_test_path_reachable_from_training"]["pass"]
        chk = by["validation_and_test_untouched"]
        assert "validation 226" in chk["detail"] and "test 365" in chk["detail"]

    def test_protected_artifacts_and_baseline_unchanged(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        by = {c["check"]: c for c in rep["checks"]}
        assert "0 modified, 0 missing, 0 unexpected" in \
            by["protected_artifacts_unchanged"]["detail"]
        assert by["frozen_baseline_artifacts_unchanged"]["pass"] is True

    def test_baseline_comparison_normalises_json_lists(self):
        """Regression: tuples vs lists made all 16 baseline files look changed."""
        snap = json.loads((TM / "baseline_snapshot.json").read_text(
            encoding="utf-8"))["files"]
        now = {}
        for p in sorted(BASELINE.rglob("*")):
            if p.is_file():
                now[g.rel(p)] = [p.stat().st_size, p.stat().st_mtime_ns]
        norm = {k: list(v) for k, v in snap.items()}
        assert {k for k in set(norm) | set(now) if norm.get(k) != now.get(k)} == set()

    def test_nurse_prenormalization_defect_is_reported_not_repaired(self):
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        chk = next(c for c in rep["checks"]
                   if c["check"] == "prenormalized_defect_shared_and_unrepaired")
        assert "24 base arrays" in chk["detail"]
        assert "not repaired" in chk["detail"]

    def test_output_dir_is_separate_from_the_frozen_baseline(self):
        """The gate's assertion was that the output dir did not yet exist.

        Training has since legitimately created it, so global absence is no
        longer the invariant. What must still hold: the two directories are
        distinct, and the gate recorded the output dir as new at gate time.
        """
        assert BATCH.resolve() != BASELINE.resolve()
        assert not (BATCH / "checkpoints" / "official-only_s42.keras").exists()
        rep = json.loads(CORRECTED.read_text(encoding="utf-8"))
        chk = next(c for c in rep["checks"]
                   if c["check"] == "output_dir_is_new_and_distinct")
        assert "does not exist" in chk["detail"]

    def test_gate_module_cannot_train(self):
        import ast
        import inspect
        src = inspect.getsource(g)
        for banned in ("import tensorflow", "tf.keras", ".fit(", "model.compile",
                       "build_model", "train_baseline"):
            assert banned not in src, banned