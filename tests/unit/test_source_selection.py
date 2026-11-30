"""Source-selection tests.

The point of these tests is that a mode name is now a statement about a
resolved file list, not an intention. Each mode is checked against the exact
expected set of files, and the regression that motivated the change (the
recursive loader that returned auxiliary sequences for an `official-only` run)
is pinned directly.
"""
from pathlib import Path

import inspect

import numpy as np
import pytest

from ml_pipeline.training.experiment1 import source_selection as ss

REPO = Path(__file__).resolve().parents[2]
EXP100 = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"


def make_frame(rows=6, value=0.5):
    return np.full((rows, 63), value, dtype=np.float32)


@pytest.fixture()
def fake_dataset(tmp_path):
    """A tiny dataset with a known, exact file inventory per source."""
    layout = {
        ("train", "official", "AGAIN"): ["o_a1.npy", "o_a2.npy", "o_a3.npy"],
        ("train", "official", "BIRD"): ["o_b1.npy"],
        ("train", "auxiliary", "AGAIN"): ["aux_a1.npy"],
        ("train", "auxiliary", "BIRD"): ["aux_b1.npy", "aux_b2.npy"],
        ("val", "official", "AGAIN"): ["v_a1.npy"],
        ("val", "official", "BIRD"): ["v_b1.npy"],
        ("test", "official", "AGAIN"): ["t_a1.npy"],
        ("test", "official", "BIRD"): ["t_b1.npy"],
    }
    for (split, source, gloss), names in layout.items():
        d = tmp_path / split / source / gloss
        d.mkdir(parents=True)
        for n in names:
            np.save(d / n, make_frame())
    return tmp_path, layout


def expected_paths(layout, split, sources):
    return sorted(
        f"{split}/{source}/{gloss}/{name}"
        for (s, source, gloss), names in layout.items()
        if s == split and source in sources
        for name in names)


def test_official_only_loads_exactly_the_official_files(fake_dataset):
    data, layout = fake_dataset
    sel = ss.resolve_split_files(data, "train", "official-only")
    got = sorted(s.relative_path for s in sel.samples)
    assert got == expected_paths(layout, "train", {"official"})
    assert len(got) == 4


def test_official_plus_auxiliary_loads_exactly_official_and_auxiliary(fake_dataset):
    data, layout = fake_dataset
    sel = ss.resolve_split_files(data, "train", "official+auxiliary")
    got = sorted(s.relative_path for s in sel.samples)
    assert got == expected_paths(layout, "train", {"official", "auxiliary"})
    assert len(got) == 7


def test_official_only_excludes_every_auxiliary_path(fake_dataset):
    data, _ = fake_dataset
    sel = ss.resolve_split_files(data, "train", "official-only")
    assert [s for s in sel.samples if s.source == "auxiliary"] == []
    assert all("/official/" in s.relative_path for s in sel.samples)


def test_official_selection_is_a_strict_subset_of_the_auxiliary_selection(fake_dataset):
    data, _ = fake_dataset
    official = {s.relative_path
                for s in ss.resolve_split_files(data, "train", "official-only").samples}
    both = {s.relative_path
            for s in ss.resolve_split_files(data, "train", "official+auxiliary").samples}
    assert official < both
    assert len(both - official) == 3


def test_auxiliary_mode_reports_its_own_source_counts(fake_dataset):
    data, _ = fake_dataset
    labels = ["AGAIN", "BIRD"]
    _, _, kept, summary = ss.load_training_arrays(data, "official+auxiliary", labels)
    assert summary["by_source"] == {"auxiliary": 3, "official": 4}
    assert summary["samples_loaded"] == 7


def test_unknown_mode_is_rejected(fake_dataset):
    data, _ = fake_dataset
    with pytest.raises(ss.SourceSelectionError, match="unknown source mode"):
        ss.resolve_split_files(data, "train", "everything-please")


def test_unlabelled_flat_layout_is_refused_without_declaration(tmp_path):
    d = tmp_path / "train" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "x.npy", make_frame())
    with pytest.raises(ss.SourceSelectionError, match="does not carry a source"):
        ss.resolve_split_files(tmp_path, "train", "official-only")


def test_unlabelled_flat_layout_is_accepted_only_when_declared(tmp_path):
    d = tmp_path / "train" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "x.npy", make_frame())
    sel = ss.resolve_split_files(tmp_path, "train", "official-only",
                                 flat_source="official")
    assert [s.relative_path for s in sel.samples] == ["train/AGAIN/x.npy"]
    assert sel.samples[0].source == "official"


def test_unknown_source_directory_is_rejected(tmp_path):
    d = tmp_path / "train" / "somewhere-else" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "x.npy", make_frame())
    with pytest.raises(ss.SourceSelectionError, match="unknown source"):
        ss.resolve_split_files(tmp_path, "train", "official+auxiliary")


def test_auxiliary_mode_is_refused_for_validation_and_test(fake_dataset):
    data, _ = fake_dataset
    for split in ("val", "test"):
        with pytest.raises(ss.SourceSelectionError, match="train-only"):
            ss.resolve_split_files(data, split, "official+auxiliary")


def test_training_loader_takes_no_split_argument():
    """Training arrays are reachable only through a train-only entry point."""
    params = list(inspect.signature(ss.load_training_arrays).parameters)
    assert params == ["data_dir", "mode", "labels", "manifest", "flat_source"]
    assert "split" not in params


def test_evaluation_loader_refuses_train(fake_dataset):
    data, _ = fake_dataset
    with pytest.raises(ss.SourceSelectionError, match="val' or 'test"):
        ss.load_evaluation_arrays(data, "train", ["AGAIN", "BIRD"])


def test_evaluation_loader_is_official_only(fake_dataset):
    data, layout = fake_dataset
    for split in ("val", "test"):
        sel = ss.resolve_split_files(data, split, "official-only")
        assert sorted(s.relative_path for s in sel.samples) == expected_paths(
            layout, split, {"official"})


def test_no_selected_file_escapes_its_split_directory(fake_dataset):
    data, _ = fake_dataset
    for mode in ("official-only", "official+auxiliary"):
        sel = ss.resolve_split_files(data, "train", mode)
        for s in sel.samples:
            assert s.relative_path.startswith("train/")


def test_short_sequences_are_dropped_and_counted(tmp_path):
    d = tmp_path / "train" / "official" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "long.npy", make_frame(9))
    np.save(d / "short.npy", make_frame(4))
    _, _, kept, summary = ss.load_training_arrays(tmp_path, "official-only",
                                                  ["AGAIN"])
    assert [s.relative_path for s in kept] == ["train/official/AGAIN/long.npy"]
    assert summary["samples_loaded"] == 1
    assert summary["files_rejected_too_short"] == 1


def test_label_indices_follow_the_declared_label_space(fake_dataset):
    data, _ = fake_dataset
    labels = ["AGAIN", "BIRD", "CAR"]
    _, y, kept, summary = ss.load_training_arrays(data, "official+auxiliary",
                                                  labels)
    assert list(y) == [labels.index(s.gloss) for s in kept]
    assert len(labels) == summary["classes_with_at_least_one_sample"] + len(
        summary["classes_with_zero_samples"])
    assert summary["classes_with_zero_samples"] == ["CAR"]


def test_class_with_no_selected_sample_keeps_its_output_index(tmp_path):
    d = tmp_path / "train" / "official" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "only.npy", make_frame())
    labels = ["AGAIN", "BIRD"]
    X, y, kept, summary = ss.load_training_arrays(tmp_path, "official-only",
                                                  labels)
    assert X.shape[0] == 1
    assert labels[y[0]] == "AGAIN"
    assert summary["classes_with_zero_samples"] == ["BIRD"]


def test_selection_that_resolves_nothing_is_an_error(tmp_path):
    (tmp_path / "train" / "official" / "AGAIN").mkdir(parents=True)
    with pytest.raises(ss.SourceSelectionError, match="zero usable samples"):
        ss.load_training_arrays(tmp_path, "official-only", ["AGAIN"])


def test_gloss_outside_the_label_space_is_rejected(tmp_path):
    d = tmp_path / "train" / "official" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "x.npy", make_frame())
    with pytest.raises(ss.SourceSelectionError, match="not in the"):
        ss.load_training_arrays(tmp_path, "official-only", ["BIRD"])


def test_cross_check_detects_a_count_mismatch(fake_dataset, monkeypatch):
    data, layout = fake_dataset
    labels = ["AGAIN", "BIRD"]
    _, _, kept, summary = ss.load_training_arrays(data, "official-only", labels)
    checks = ss.cross_check_against_manifest(
        data, {"split_counts": {"train": 999}, "auxiliary_count": 3},
        "official-only", labels, kept, summary)
    assert checks["pass"] is False
    assert "manifest_train_total" not in checks["failures"]
    assert "selected_matches_expected" not in checks["failures"]


def test_cross_check_passes_on_a_consistent_selection(fake_dataset):
    data, _ = fake_dataset
    labels = ["AGAIN", "BIRD"]
    _, _, kept, summary = ss.load_training_arrays(data, "official-only", labels)
    checks = ss.cross_check_against_manifest(
        data, {"split_counts": {"train": 7}, "auxiliary_count": 3},
        "official-only", labels, kept, summary)
    assert checks["pass"] is True
    assert checks["failures"] == []


def test_audit_log_records_every_split_that_was_read(fake_dataset):
    data, _ = fake_dataset
    ss.reset_audit()
    ss.load_training_arrays(data, "official-only", ["AGAIN", "BIRD"])
    ss.load_evaluation_arrays(data, "val", ["AGAIN", "BIRD"])
    log = ss.audit_log()
    assert [(e["split"], e["source_mode"], e["files_selected"]) for e in log] == [
        ("train", "official-only", 4), ("val", "official-only", 2)]
    assert [e["files_excluded_by_source"] for e in log] == [3, 0]


def test_audit_log_shows_the_excluded_auxiliary_files(fake_dataset):
    data, _ = fake_dataset
    ss.reset_audit()
    ss.load_training_arrays(data, "official-only", ["AGAIN", "BIRD"])
    entry = ss.audit_log()[-1]
    assert entry["npy_files_in_split"] == 7
    assert entry["files_excluded_by_source"] == 3
    assert entry["files_by_source_seen"] == {"official": 4}


def test_source_manifest_records_the_resolution(fake_dataset):
    data, _ = fake_dataset
    labels = ["AGAIN", "BIRD"]
    _, _, kept, summary = ss.load_training_arrays(data, "official-only", labels)
    manifest = ss.source_manifest(data, labels, {"train": summary}, {})
    assert manifest["num_classes"] == 2
    assert manifest["dataset_files_modified"] is False
    assert manifest["splits"]["train"]["samples_loaded"] == 4
    assert manifest["min_frames_to_keep"] == ss.MIN_FRAMES


def test_legacy_recursive_loader_still_ignores_source_mode():
    """Pins the defect that motivated this module.

    The c99 loader walks the split with rglob and has no way to be told
    official-only from official+auxiliary — there is no source argument at all,
    which is the structural reason the defect existed. If someone repairs c99
    later this test will fail, which is the point.
    """
    c99 = pytest.importorskip("ml_pipeline.training.c99.train")

    legacy_params = inspect.signature(c99.load_split).parameters
    assert "use_aux" not in legacy_params
    assert "mode" not in legacy_params
    assert "source" not in legacy_params

    legacy_train = c99.load_split("train", EXP100)
    assert legacy_train[0].shape[0] == 896

    fixed_official = ss.resolve_split_files(EXP100, "train", "official-only")
    assert len(fixed_official.samples) == 705
    assert len(fixed_official.samples) < legacy_train[0].shape[0]


@pytest.mark.skipif(not EXP100.is_dir(), reason="exp_100 dataset not present")
class TestRealDataset:
    manifest = None

    @pytest.fixture(autouse=True)
    def _load(self):
        type(self).manifest = ss.read_manifest(EXP100)

    def test_declared_official_train_total(self):
        labels = self.manifest["classes"]
        _, _, kept, summary = ss.load_training_arrays(
            EXP100, "official-only", labels)
        assert summary["samples_loaded"] == 705
        assert summary["by_source"] == {"official": 705}
        assert all(s.source == "official" for s in kept)

    def test_declared_auxiliary_train_total(self):
        labels = self.manifest["classes"]
        _, _, kept, summary = ss.load_training_arrays(
            EXP100, "official+auxiliary", labels)
        assert summary["by_source"] == {"auxiliary": 191, "official": 705}
        assert summary["samples_loaded"] == 896
        assert sum(1 for s in kept if s.source == "auxiliary") == 191

    def test_both_modes_match_the_manifest_arithmetic(self):
        labels = self.manifest["classes"]
        for mode in ("official-only", "official+auxiliary"):
            _, _, kept, summary = ss.load_training_arrays(EXP100, mode, labels)
            checks = ss.cross_check_against_manifest(
                EXP100, self.manifest, mode, labels, kept, summary)
            assert checks["pass"] is True, checks["failures"]

    def test_official_only_leaves_labels_untrained(self):
        labels = self.manifest["classes"]
        _, _, _, summary = ss.load_training_arrays(
            EXP100, "official-only", labels)
        zero = summary["classes_with_zero_samples"]
        below = summary["classes_below_train_floor_10"]
        assert len(zero) == 6
        assert len(below) == 69
        assert len(zero) + len(below) == 75
        assert set(zero) & set(below) == set()
        assert len(zero) + len(below) + sum(
            1 for g in labels if g not in set(zero) | set(below)) == 100

    def test_val_and_test_are_official_only_and_unchanged(self):
        labels = self.manifest["classes"]
        _, _, _, val = ss.load_evaluation_arrays(EXP100, "val", labels)
        _, _, _, test = ss.load_evaluation_arrays(EXP100, "test", labels)
        assert val["samples_loaded"] == self.manifest["split_counts"]["val"] == 226
        assert test["samples_loaded"] == self.manifest["split_counts"]["test"] == 365
        assert val["by_source"] == {"official": 226}
        assert test["by_source"] == {"official": 365}

    def test_auxiliary_data_exists_only_under_train(self):
        assert not (EXP100 / "val" / "auxiliary").exists()
        assert not (EXP100 / "test" / "auxiliary").exists()

    def test_label_indices_span_the_full_declared_vocabulary(self):
        labels = self.manifest["classes"]
        for mode in ("official-only", "official+auxiliary"):
            _, y, kept, _ = ss.load_training_arrays(EXP100, mode, labels)
            assert len(labels) == 100
            assert [labels[i] for i in y] == [s.gloss for s in kept]