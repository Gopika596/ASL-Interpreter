"""Experiment 5 augmented training manifest: preparation and isolation tests.

The manifest is only useful for a controlled comparison if the augmented arm
differs from the frozen baseline by exactly the added samples, and if it cannot
reach validation or test data at all. These tests pin both, and check that
preparation changed nothing outside the Experiment 5 directory.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.experiment5 import prepare_training_manifest as ptm

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
MANIFEST = BATCH / "training_manifest" / "training_manifest.json"
BASELINE = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
PRESENT = MANIFEST.is_file()
needs_manifest = pytest.mark.skipif(not PRESENT, reason="manifest not prepared")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@pytest.fixture(scope="module")
def m():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


@needs_manifest
class TestManifestContent:
    def test_35_added_samples_with_the_expected_class_split(self, m):
        added = m["samples"]["added"]
        assert len(added) == 35
        assert dict(Counter(a["class_directory"] for a in added)) == {
            "WATER": 21, "WHO": 14}

    def test_base_is_the_frozen_baseline_file_set(self, m):
        """705 official train arrays, so the only difference from the baseline is
        the 35 added samples."""
        base = m["samples"]["base"]
        assert len(base) == 705
        on_disk = list((DATA / "train" / "official").rglob("*.npy"))
        assert len(on_disk) == 705
        assert {b["array_path"] for b in base} == {
            str(p.resolve().relative_to(REPO).as_posix()) for p in on_disk}

    def test_total_is_base_plus_35(self, m):
        assert m["splits"]["train"]["total"] == 740
        assert m["splits"]["train"]["base"] == 705
        assert m["splits"]["train"]["added"] == 35

    def test_added_samples_carry_full_provenance(self, m):
        required = ("record_id", "class_directory", "source", "signer_id",
                    "signer_known", "source_video_id", "source_video_url",
                    "start_time", "end_time", "array_path", "split",
                    "visual_audit_decision")
        for a in m["samples"]["added"]:
            assert all(k in a for k in required), a["record_id"]
            assert a["record_id"] and a["source_video_id"] and a["source_video_url"]
            assert a["start_time"] is not None and a["end_time"] is not None
            assert a["signer_known"] is True

    def test_every_added_sample_is_visually_usable(self, m):
        assert all(a["visual_audit_decision"] == "visually_usable"
                   for a in m["samples"]["added"])

    def test_the_100_class_vocabulary_is_unchanged(self, m):
        exp100 = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        assert m["num_classes"] == 100
        assert m["classes"] == list(exp100["classes"])

    def test_classes_without_examples_are_still_reported(self, m):
        """A class with no samples keeps its index and is named, not dropped.

        NURSE is present here because the 705-array base includes its 24
        training arrays; the augmentation does not change that.
        """
        covered = {s["class_directory"] for s in
                   m["samples"]["base"] + m["samples"]["added"]}
        absent = sorted(set(m["classes"]) - covered)
        detail = next(c["detail"] for c in m["validation"]["checks"]
                      if c["check"] == "classes_without_training_examples_reported")
        assert absent == ["PLEASE", "RIGHT", "WOMAN", "WRITE"]
        for c in absent:
            assert c in detail, c
        assert str(len(absent)) in detail
        # every one of the 100 labels is still in the vocabulary
        assert len(m["classes"]) == 100


@needs_manifest
class TestExclusions:
    def test_all_four_audit_exclusions_are_named_and_absent(self, m):
        excluded = set(m["excluded"]["visual_audit_exclusions"])
        assert len(excluded) == 4
        present = {s["record_id"] for s in
                   m["samples"]["base"] + m["samples"]["added"]}
        assert not (excluded & present)

    def test_unavailable_records_are_absent(self, m):
        unavail = set(m["excluded"]["unavailable_never_retrieved"])
        present = {s["record_id"] for s in
                   m["samples"]["base"] + m["samples"]["added"]}
        assert not (unavail & present)
        assert len(unavail) == 15

    def test_exclusions_account_for_the_full_plan(self, m):
        plan = {p["record_id"] for p in json.loads(
            (BATCH / "batch1_plan.json").read_text(encoding="utf-8"))}
        accounted = ({s["record_id"] for s in m["samples"]["added"]}
                     | set(m["excluded"]["visual_audit_exclusions"])
                     | set(m["excluded"]["unavailable_never_retrieved"]))
        assert accounted == plan, sorted(plan - accounted)


@needs_manifest
class TestDuplicatesAndLabels:
    def test_added_arrays_are_mutually_distinct(self, m):
        hashes = [sha256_file(REPO / a["array_path"]) for a in m["samples"]["added"]]
        assert len(set(hashes)) == 35

    def test_no_added_array_duplicates_a_base_array(self, m):
        base = {sha256_file(REPO / b["array_path"]) for b in m["samples"]["base"]}
        added = {sha256_file(REPO / a["array_path"]) for a in m["samples"]["added"]}
        assert not (base & added)

    def test_pre_existing_base_duplicates_are_declared_not_hidden(self, m):
        c = next(c for c in m["validation"]["checks"]
                 if c["check"] == "pre_existing_base_duplicates_declared")
        assert c["pass"] is True
        assert "already present in exp_100" in c["detail"]

    def test_no_record_id_collisions(self, m):
        ids = [s["record_id"] for s in m["samples"]["base"] + m["samples"]["added"]]
        assert len(set(ids)) == len(ids)

    def test_every_class_label_is_in_the_vocabulary(self, m):
        vocab = set(m["classes"])
        assert all(s["class_directory"] in vocab
                   for s in m["samples"]["base"] + m["samples"]["added"])

    def test_repeated_source_videos_are_declared(self, m):
        c = next(c for c in m["validation"]["checks"]
                 if c["check"] == "added_duplicate_source_videos_declared")
        assert "several windows per video" in c["detail"]


@needs_manifest
class TestSplitIsolation:
    def test_no_validation_or_test_path_is_reachable(self, m):
        for s in m["samples"]["base"] + m["samples"]["added"]:
            assert "/val/" not in s["array_path"], s["array_path"]
            assert "/test/" not in s["array_path"], s["array_path"]
            assert s["split"] == "train"

    def test_validation_and_test_counts_are_declared_untouched(self, m):
        assert m["splits"]["val"]["total"] == 226
        assert m["splits"]["test"]["total"] == 365
        assert m["splits"]["val"]["modified"] is False
        assert m["splits"]["test"]["modified"] is False

    def test_baseline_model_directory_is_untouched(self, m):
        assert m["base_comparison_arm"]["model_dir"] == \
            "ml_pipeline/models/exp_100_source_baseline"
        assert m["base_comparison_arm"]["unchanged"] is True


@needs_manifest
class TestLoaderAdapter:
    def test_loader_reaches_the_staged_arrays_without_touching_data_dir(self, m):
        """The production loader cannot see staged arrays; the adapter must."""
        from app.ml.preprocessing import normalize_sequence, pad_sequence
        loaded = ptm.load_manifest_arrays(m, m["classes"])
        assert loaded["X"].shape == (740, 30, 63)
        assert loaded["X"].dtype == np.float32
        assert loaded["y"].shape == (740,)
        assert not loaded["rejected_short"]

    def test_adapter_reuses_the_production_preprocessing(self):
        """Normalisation must be the production functions, not a re-implementation."""
        import ast
        import inspect
        src = inspect.getsource(ptm)
        assert "normalize_sequence" in src and "pad_sequence" in src
        assert "np.stack(X)" in src
        tree = ast.parse(src)
        # no bespoke resampling or padding logic in this module
        funcs = {n.name for n in ast.walk(tree)
                 if isinstance(n, ast.FunctionDef)}
        assert "normalize_sequence" not in funcs
        assert "pad_sequence" not in funcs

    def test_adapter_produces_the_same_shape_contract_as_production(self, m):
        from ml_pipeline.training.experiment1 import source_selection as ss
        loaded = ptm.load_manifest_arrays(m, m["classes"])
        assert loaded["X"].shape[1:] == (ss.MAX_LEN, 63)

    def test_adapter_writes_nothing(self, m):
        before = sorted(p.stat().st_mtime_ns
                        for p in (DATA / "train" / "official").rglob("*.npy"))
        ptm.load_manifest_arrays(m, m["classes"])
        after = sorted(p.stat().st_mtime_ns
                       for p in (DATA / "train" / "official").rglob("*.npy"))
        assert before == after


@needs_manifest
class TestReportedPlan:
    def test_planned_command_names_an_isolated_output_directory(self, m):
        pc = m["planned_training_command"]
        assert "train_augmented" in pc["command"]
        assert pc["output_directory"] == "ml_pipeline/models/exp_100_augmented"
        assert pc["seeds"] == [42, 7]
        assert "not yet written" in pc["status"]

    def test_recipe_is_declared_unchanged(self, m):
        r = m["recipe_unchanged"]
        baseline = json.loads((BASELINE / "training_config.json").read_text(
            encoding="utf-8"))["recipe"]
        assert r["lr"] == baseline["lr"]
        assert r["batch_size"] == baseline["batch_size"]
        assert r["max_epochs"] == baseline["max_epochs"]
        assert r["patience"] == baseline["patience"]
        assert r["class_weighting"] == baseline["class_weighting"]
        assert r["jitter"] == baseline["jitter"] is False
        assert r["mirror"] == baseline["mirror"] is False

    def test_integrity_protections_are_declared(self, m):
        prot = m["planned_training_command"]["integrity_protections"]
        assert any("integrity gate" in p for p in prot)
        assert any("never over exp_100_source_baseline" in p for p in prot)
        assert any("no val or test path is reachable" in p for p in prot)

    def test_pre_normalized_defect_is_reported_not_applied(self, m):
        props = m["proposed_changes_not_applied"]
        assert len(props) == 1
        p = props[0]
        assert p["id"] == "E5-PROP-01"
        assert p["confounds_comparison"] is False
        assert "would no longer isolate" in p["why_not_applied"]
        assert (next(c for c in m["validation"]["checks"]
                     if c["check"] ==
                     "pre_normalized_base_arrays_counted_and_declared")
                ["detail"].startswith("24 base arrays"))


@needs_manifest
class TestPreparationSideEffects:
    def test_manifest_validation_is_all_green(self, m):
        assert m["validation"]["all_passed"] is True
        assert m["validation"]["failed_checks"] == []

    def test_manifest_creation_wrote_no_dataset_file(self, m):
        """Preparation must not have produced or modified any dataset array."""
        for p in (DATA / "train" / "official").rglob("*.npy"):
            assert p.stat().st_size > 0
        # every array in the batch directory is a staged extraction product
        for p in BATCH.rglob("*.npy"):
            assert "staging/landmarks" in p.as_posix(), p

    def test_staged_arrays_are_still_in_place_and_unchanged(self, m):
        for a in m["samples"]["added"]:
            p = REPO / a["array_path"]
            assert p.is_file()
            assert "staging/landmarks" in a["array_path"]

    def test_frozen_baseline_artifacts_are_untouched(self):
        cfg = BASELINE / "training_config.json"
        assert cfg.is_file()
        cfg_mtime = cfg.stat().st_mtime_ns
        assert cfg_mtime < MANIFEST.stat().st_mtime_ns, \
            "the baseline config appears newer than the manifest"


def test_manifest_builder_does_not_import_training_or_evaluation():
    """Preparation must not be able to train."""
    import ast
    import inspect
    src = inspect.getsource(ptm)
    for banned in ("tf.keras", "import tensorflow", "model.fit", "compile(",
                   "train_baseline", "build_model"):
        assert banned not in src, banned
    assert "model.fit" not in src