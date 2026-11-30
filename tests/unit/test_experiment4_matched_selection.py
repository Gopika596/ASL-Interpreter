"""Experiment 4 matched-selection tests.

The experiment is only interpretable if all three arms saw the same files and if
neither the trainer nor the selector can reach the test split. Both properties
are asserted here, on a synthetic dataset and on the real one.
"""
from pathlib import Path

import inspect

import numpy as np
import pytest

from ml_pipeline.training.experiment1 import source_selection as ss
from ml_pipeline.training.experiment4 import matched_selection as ms
from ml_pipeline.training.experiment4 import trajectory_features as tf

REPO = Path(__file__).resolve().parents[2]
EXP100 = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
RAW = "raw"
PRE = "pre"


@pytest.fixture()
def mixed_dataset(tmp_path):
    """Two raw (T,21,3) files and one pre-normalized (T,63) file per class."""
    rng = np.random.default_rng(0)

    def raw_seq(seed):
        pts = rng.normal(0.5, 0.05, (30, 21, 3)).astype(np.float32)
        pts[:, 0, 0] = np.linspace(0.2, 0.8, 30)
        pts[:, 9] = pts[:, 0] + np.float32([0.0, -0.1, 0.0])
        return pts

    layout = {
        ("train", RAW, "AGAIN"): ["o_a1.npy", "o_a2.npy"],
        ("train", RAW, "BIRD"): ["o_b1.npy"],
        ("train", PRE, "BIRD"): ["nurse_b1.npy"],
        ("train", "auxiliary", "AGAIN"): ["aux_a1.npy"],
        ("val", RAW, "AGAIN"): ["v_a1.npy"],
        ("val", PRE, "AGAIN"): ["v_a2.npy"],
        ("val", RAW, "BIRD"): ["v_b1.npy"],
        ("test", RAW, "AGAIN"): ["t_a1.npy"],
    }
    for (split, source, gloss), names in layout.items():
        d = tmp_path / split / "official" / gloss if source != "auxiliary" \
            else tmp_path / split / "auxiliary" / gloss
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            np.save(d / n, np.zeros((30, 63), np.float32) if source == PRE
                    else raw_seq(abs(hash(n)) % 1000))
    return tmp_path, layout


# --------------------------------------------------------------------------- #
# Exclusion                                                                    #
# --------------------------------------------------------------------------- #
def test_prenormalized_files_are_excluded(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    assert sorted(sel.paths) == ["train/official/AGAIN/o_a1.npy",
                                 "train/official/AGAIN/o_a2.npy",
                                 "train/official/BIRD/o_b1.npy"]
    assert sel.excluded_paths == ("train/official/BIRD/nurse_b1.npy",)
    assert sel.candidate_count == 4


def test_exclusion_drops_the_class_entirely_when_that_is_all_it_had(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    assert {s.gloss for s in sel.samples} == {"AGAIN", "BIRD"}
    sel2 = ms.resolve_matched_files(data, "val", "official-only")
    labels = ["AGAIN", "BIRD", "CAR"]
    summary = ms.summarise(sel2, labels)
    assert summary["prenormalized_files_excluded"] == 1
    assert summary["raw_landmark_files_kept"] == 2
    assert summary["classes_losing_every_sample_to_the_exclusion"] == ["AGAIN"]


def test_exclusion_never_zero_fills(mixed_dataset):
    """A zero block would be a perfect class signature; it must not appear."""
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "val", "official-only")
    cal = tf.compute_placebo_calibration(np.random.default_rng(
        1).normal(0, 1, (4, tf.BLOCK_DIM)))
    for arm in ("A1", "A2"):
        X, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], arm,
                                         calibration=cal)
        assert np.abs(X[:, :, tf.BASE_DIM:]).max() > 0.0


def test_a_selection_with_no_raw_files_is_an_error(tmp_path):
    d = tmp_path / "train" / "official" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "only.npy", np.zeros((30, 63), np.float32))
    with pytest.raises(ms.MatchedSelectionError, match="zero usable raw"):
        ms.resolve_matched_files(tmp_path, "train", "official-only")


def test_an_unexpected_raw_shape_is_refused(tmp_path):
    d = tmp_path / "train" / "official" / "AGAIN"
    d.mkdir(parents=True)
    np.save(d / "odd.npy", np.zeros((30, 5, 3), np.float32))
    with pytest.raises(ms.MatchedSelectionError, match="unexpected raw shape"):
        ms.resolve_matched_files(tmp_path, "train", "official-only")


# --------------------------------------------------------------------------- #
# Arm identity                                                                 #
# --------------------------------------------------------------------------- #
def test_all_arms_are_built_from_the_same_file_list(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    cal = tf.compute_placebo_calibration(
        np.random.default_rng(2).normal(0, 1, (4, tf.BLOCK_DIM)))
    built = {a: ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], a,
                                    calibration=cal) for a in tf.ARMS}
    lists = {tuple(s.relative_path for s in built[a][2]) for a in tf.ARMS}
    assert len(lists) == 1
    assert all(np.array_equal(built["A0"][1], built[a][1]) for a in tf.ARMS)


def test_base_features_are_byte_identical_across_arms(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    cal = tf.compute_placebo_calibration(
        np.random.default_rng(3).normal(0, 1, (4, tf.BLOCK_DIM)))
    X0, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A0")
    for arm in ("A1", "A2"):
        Xa, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], arm,
                                          calibration=cal)
        assert np.array_equal(X0[:, :, :tf.BASE_DIM], Xa[:, :, :tf.BASE_DIM])
        assert Xa.shape[2] == tf.ARM_FEATURE_DIM[arm]


def test_feature_widths_and_no_masked_timestep(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    cal = tf.compute_placebo_calibration(
        np.random.default_rng(4).normal(0, 1, (4, tf.BLOCK_DIM)))
    for arm, width in tf.ARM_FEATURE_DIM.items():
        X, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], arm,
                                         calibration=cal)
        assert X.shape[1:] == (ss.MAX_LEN, width)
        assert np.all(X == 0.0, axis=-1).sum() == 0


def test_a2_requires_a_calibration(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    with pytest.raises(ms.MatchedSelectionError, match="requires a placebo"):
        ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A2")


def test_a2_is_reproducible_across_rebuilds(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    cal = tf.compute_placebo_calibration(
        np.random.default_rng(5).normal(0, 1, (4, tf.BLOCK_DIM)))
    first, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A2",
                                         calibration=cal)
    second, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A2",
                                          calibration=cal)
    assert np.array_equal(first, second)


def test_a2_differs_from_a1_on_the_same_files(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    cal = tf.compute_placebo_calibration(
        np.random.default_rng(6).normal(0, 1, (4, tf.BLOCK_DIM)))
    X1, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A1",
                                      calibration=cal)
    X2, _, _, _ = ms.build_arm_arrays(data, sel, ["AGAIN", "BIRD"], "A2",
                                      calibration=cal)
    assert not np.array_equal(X1[:, :, tf.BASE_DIM:], X2[:, :, tf.BASE_DIM:])


# --------------------------------------------------------------------------- #
# Label space and scope                                                         #
# --------------------------------------------------------------------------- #
def test_a_label_with_no_sample_keeps_its_output_index(mixed_dataset):
    data, _ = mixed_dataset
    sel = ms.resolve_matched_files(data, "train", "official-only")
    labels = ["AGAIN", "BIRD", "CAR"]
    X, y, kept, _ = ms.build_arm_arrays(data, sel, labels, "A0")
    assert X.shape[0] == 3
    assert [labels[i] for i in y] == [s.gloss for s in kept]
    assert "CAR" not in {s.gloss for s in kept}


def test_trainable_scope_needs_both_a_train_and_a_val_sample():
    train = {"A": 3, "B": 1, "C": 1, "D": 0}
    val = {"A": 2, "B": 5, "C": 0, "D": 1}
    assert ms.trainable_scope(train, val) == ["A", "B"]


def test_trainable_scope_excludes_measurable_but_untrained_labels():
    train = {"A": 1, "NURSE": 0}
    val = {"A": 1, "NURSE": 2}
    assert ms.trainable_scope(train, val) == ["A"]
    assert ms.measurable_scope(val, ["A", "NURSE"]) == ["A", "NURSE"]


# --------------------------------------------------------------------------- #
# Test-split containment                                                       #
# --------------------------------------------------------------------------- #
def test_selector_refuses_the_test_split(mixed_dataset):
    data, _ = mixed_dataset
    with pytest.raises(ms.MatchedSelectionError, match="not reachable"):
        ms.resolve_matched_files(data, "test")


def test_training_entry_point_takes_no_split_argument():
    assert "split" not in inspect.signature(ms.load_matched_training).parameters


def test_validation_entry_point_is_pinned_to_val():
    src = inspect.getsource(ms.load_matched_validation)
    assert "split" not in inspect.signature(
        ms.load_matched_validation).parameters
    assert 'resolve_matched_files(data_dir, "val"' in src.replace("'", '"')


def test_experiment4_never_imports_a_test_loader():
    src = inspect.getsource(ms)
    assert 'resolve_matched_files(data_dir, "test"' not in src
    assert "load_split" not in src


def test_forbidden_splits_are_declared():
    assert ms.FORBIDDEN_SPLITS == ("test",)
    assert ms.EVAL_SPLITS == ("val",)


# --------------------------------------------------------------------------- #
# Real dataset                                                                 #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not EXP100.is_dir(), reason="exp_100 dataset not present")
class TestRealDataset:
    @pytest.fixture(scope="class")
    def labels(self):
        return list(ss.read_manifest(EXP100)["classes"])

    def test_matched_counts_are_681_train_and_225_val(self, labels):
        train = ms.resolve_matched_files(EXP100, "train", "official-only")
        val = ms.resolve_matched_files(EXP100, "val", "official-only")
        assert len(train.samples) == 681
        assert len(val.samples) == 225
        assert len(train.excluded_prenormalized) == 24
        assert len(val.excluded_prenormalized) == 1

    def test_the_25_exclusions_are_exactly_the_pre_normalized_files(self, labels):
        train = ms.resolve_matched_files(EXP100, "train", "official-only")
        val = ms.resolve_matched_files(EXP100, "val", "official-only")
        excluded = list(train.excluded_paths) + list(val.excluded_paths)
        assert len(excluded) == 25
        assert all(Path(p).name.startswith("nurse_") for p in train.excluded_paths)
        for split, sel in (("train", train), ("val", val)):
            for s in sel.samples + sel.excluded_prenormalized:
                assert s.relative_path.startswith(f"{split}/official/")

    def test_nurse_ends_with_zero_official_training_samples(self, labels):
        train = ms.resolve_matched_files(EXP100, "train", "official-only")
        summary = ms.summarise(train, labels)
        assert "NURSE" in labels
        assert summary["per_class_counts"].get("NURSE", 0) == 0
        assert "NURSE" in summary["classes_with_zero_samples"]

    def test_trainable_scope_is_shared_and_excludes_nurse(self, labels):
        train = ms.resolve_matched_files(EXP100, "train", "official-only")
        val = ms.resolve_matched_files(EXP100, "val", "official-only")
        scope = ms.trainable_scope(ms.summarise(train, labels)["per_class_counts"],
                                   ms.summarise(val, labels)["per_class_counts"])
        assert "NURSE" not in scope
        assert len(scope) == 65
        assert set(scope) <= set(ms.measurable_scope(
            ms.summarise(val, labels)["per_class_counts"], labels))

    def test_nurse_train_files_are_the_only_ones_removed_from_the_baseline(
            self, labels):
        baseline = ss.resolve_split_files(EXP100, "train", "official-only")
        matched = ms.resolve_matched_files(EXP100, "train", "official-only")
        assert len(baseline.samples) == 705
        assert set(matched.paths) < {s.relative_path for s in baseline.samples}
        assert set(matched.excluded_paths) == {
            s.relative_path for s in baseline.samples} - set(matched.paths)
