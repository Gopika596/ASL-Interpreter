"""Experiment 4 feature-block tests.

The two blocks under test are the treatment (wrist trajectory) and the control
(placebo). The properties that make the comparison meaningful are: the block is
derived from data that the 63 baseline features provably destroy, it is
clip-relative rather than camera-relative, it is broadcast so the ``(30, F)``
sequence contract and the baseline's masking behaviour are untouched, and the
placebo is deterministic, reproducible and label-blind.
"""
from pathlib import Path

import numpy as np
import pytest

from app.ml.preprocessing import normalize_sequence
from ml_pipeline.training.experiment4 import trajectory_features as tf

LANDMARKS = 21


def make_seq(wrist_path, seed=0):
    """A (T, 21, 3) raw array whose wrist follows *wrist_path*."""
    wrist_path = np.asarray(wrist_path, dtype=np.float32)
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, 0.05, (wrist_path.shape[0], LANDMARKS, 3)).astype(
        np.float32)
    pts[:, 0, :2] = wrist_path
    pts[:, 9] = pts[:, 0] + np.float32([0.0, -0.1, 0.0])
    return pts


def test_block_has_six_components():
    block = tf.wrist_trajectory_block(make_seq([[0.5, 0.5], [0.6, 0.4]]))
    assert block.shape == (tf.BLOCK_DIM,)
    assert len(tf.BLOCK_NAMES) == tf.BLOCK_DIM


def test_prenormalized_layout_yields_a_degenerate_block():
    """The reason the 25 pre-normalized files are excluded, asserted not assumed.

    A stored ``(T, 63)`` array has already had the wrist subtracted, so its wrist
    path is identically zero and the block collapses to zeros. Feeding it to A1
    would not add a feature, it would add a constant that reads as a class
    signature, which is why ``matched_selection`` drops those files instead.
    """
    raw = make_seq([[0.5, 0.5], [0.6, 0.4], [0.7, 0.3]])
    stored_63 = normalize_sequence(raw)
    assert stored_63.shape == (3, tf.BASE_DIM)
    assert np.abs(tf.wrist_trajectory_block(raw)).max() > 0.0
    assert np.allclose(tf.wrist_trajectory_block(stored_63), 0.0, atol=1e-6)


def test_block_is_translation_invariant():
    """The same movement recorded anywhere in frame must give the same block."""
    a = make_seq([[0.20, 0.80], [0.25, 0.75], [0.30, 0.70]])
    b = a.copy()
    b[..., :2] += np.float32([0.4, -0.3])
    assert np.allclose(tf.wrist_trajectory_block(a), tf.wrist_trajectory_block(b),
                       atol=1e-6)


def test_block_is_centred_on_the_wrist_path_mean():
    block = tf.wrist_trajectory_block(make_seq([[0.0, 0.0], [1.0, 0.0]]))
    # The block stores the start offset and the net displacement, not the end
    # offset, so the centring identity is start + end == 0 with end = start + net.
    assert block[0] + (block[0] + block[2]) == pytest.approx(0.0, abs=1e-6)
    assert block[1] + (block[1] + block[3]) == pytest.approx(0.0, abs=1e-6)
    # A path symmetric about its own mean starts half a net displacement back.
    assert block[0] == pytest.approx(-block[2] / 2.0, abs=1e-6)


def test_static_wrist_gives_a_zero_block():
    block = tf.wrist_trajectory_block(make_seq([[0.4, 0.4]] * 8))
    assert np.allclose(block, 0.0, atol=1e-6)


def test_path_length_accumulates_the_whole_trajectory():
    straight = tf.wrist_trajectory_block(
        make_seq([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]))
    assert straight[4] == pytest.approx(0.3, abs=1e-5)
    # a path that returns to its start travels further for the same endpoints
    there_and_back = tf.wrist_trajectory_block(
        make_seq([[0.0, 0.0], [0.1, 0.0], [0.0, 0.0]]))
    assert there_and_back[4] == pytest.approx(0.2, abs=1e-5)
    assert there_and_back[2] == pytest.approx(0.0, abs=1e-6)


def test_net_displacement_and_bbox_are_independent_descriptors():
    a = tf.wrist_trajectory_block(make_seq([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0]]))
    b = tf.wrist_trajectory_block(
        make_seq([[0.0, 0.0], [0.1, 0.1], [0.0, 0.2], [0.0, 0.0]]))
    assert a[2] == pytest.approx(0.2, abs=1e-6)
    assert b[2] == pytest.approx(0.0, abs=1e-6)
    assert b[5] > a[5]


def make_rigid_seq(wrist_path, seed=0):
    """A (T, 21, 3) clip of one rigid hand shape carried along *wrist_path*.

    Every landmark moves with the wrist, so the 63 wrist-relative, palm-scaled
    features are independent of where and how far the hand travels. Only the
    wrist path itself differs between two such clips.
    """
    rng = np.random.default_rng(seed)
    offsets = rng.normal(0.0, 0.05, (LANDMARKS, 3)).astype(np.float32)
    offsets[0] = 0.0
    offsets[9] = np.float32([0.0, -0.1, 0.0])
    pts = np.repeat(offsets[None, :, :], len(wrist_path), axis=0).copy()
    path = np.asarray(wrist_path, dtype=np.float32)
    pts[:, :, 0] += path[:, 0:1]
    pts[:, :, 1] += path[:, 1:2]
    return pts


def test_block_is_unrecoverable_from_the_63_baseline_features():
    """The premise of the experiment, asserted rather than assumed.

    Two clips of the same rigid hand shape that travel ten times as far produce
    byte-identical 63 baseline features, because those features are wrist-
    relative and palm-scaled. The trajectory block separates them, which is
    exactly the information A1 has and A0 does not.

    Note the block is deliberately clip-relative, so a pure translation of the
    whole hand must *not* change it; that is what makes the treatment immune to
    camera and signer position. See ``test_block_is_translation_invariant``.
    """
    small = make_rigid_seq([[0.10, 0.10], [0.12, 0.12], [0.15, 0.15]])
    large = make_rigid_seq([[0.00, 0.00], [0.25, 0.25], [0.50, 0.50]])
    assert np.allclose(normalize_sequence(small), normalize_sequence(large),
                       atol=1e-6)
    small_block, large_block = (tf.wrist_trajectory_block(small),
                                tf.wrist_trajectory_block(large))
    assert not np.allclose(small_block, large_block)
    for i in (tf.BLOCK_NAMES.index("path_length"),
              tf.BLOCK_NAMES.index("bbox_diagonal")):
        assert large_block[i] > 5 * small_block[i], tf.BLOCK_NAMES[i]


def test_as_landmark_frames_rejects_a_wrong_width():
    with pytest.raises(ValueError, match="must have 63 columns"):
        tf.as_landmark_frames(np.zeros((4, 40), dtype=np.float32))


def test_prenormalized_detection():
    assert tf.is_prenormalized(np.zeros((30, 63), dtype=np.float32)) is True
    assert tf.is_prenormalized(np.zeros((30, 21, 3), dtype=np.float32)) is False


def test_broadcast_block_repeats_the_descriptor_over_every_frame():
    seq = make_seq([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    block = tf.build_frame_block(seq, "A1", None)
    assert block.shape == (4, tf.BLOCK_DIM)
    assert np.all(block == block[0])
    assert tf.build_frame_block(seq, "A0", None) is None


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="unknown arm"):
        tf.build_frame_block(make_seq([[0.1, 0.1]]), "A9", None)


# --------------------------------------------------------------------------- #
# Placebo control                                                              #
# --------------------------------------------------------------------------- #
def make_calibration(seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    return {"mean": rng.normal(0, 0.3, tf.BLOCK_DIM).tolist(),
            "std": (np.abs(rng.normal(1, 0.2, tf.BLOCK_DIM)) * scale).tolist()}


def test_placebo_is_deterministic_for_the_same_array():
    cal = make_calibration()
    seq = make_seq([[0.1, 0.2], [0.3, 0.4]])
    assert np.array_equal(tf.placebo_block(seq, cal),
                          tf.placebo_block(seq.copy(), cal))


def test_placeaco_varies_between_different_arrays():
    cal = make_calibration()
    a = tf.placebo_block(make_seq([[0.1, 0.2], [0.3, 0.4]], seed=1), cal)
    b = tf.placebo_block(make_seq([[0.5, 0.5], [0.6, 0.6]], seed=2), cal)
    assert not np.array_equal(a, b)


def test_placebo_seed_does_not_depend_on_the_filename():
    """Filenames in this dataset embed the class index, so they must not be used."""
    cal = make_calibration()
    seq = make_seq([[0.1, 0.2], [0.3, 0.4]])
    calibration = tf.compute_placebo_calibration(
        np.stack([tf.wrist_trajectory_block(make_seq([[0.0, 0.0], [0.1, 0.1]],
                                                      seed=s)) for s in range(8)]))
    assert calibration["filename_used_as_seed"] is False
    assert "c{label:03d}" in calibration["filename_rejected_because"]
    # the same bytes must give the same block no matter what it is called
    assert np.array_equal(tf.placebo_block(seq, calibration),
                          tf.placebo_block(seq, calibration))


def test_content_digest_tracks_content_not_identity():
    a = make_seq([[0.1, 0.2], [0.3, 0.4]], seed=1)
    b = make_seq([[0.1, 0.2], [0.3, 0.4]], seed=2)
    assert tf.content_digest(a) != tf.content_digest(b)
    assert tf.content_digest(a) == tf.content_digest(a.copy())


def test_placebo_respects_the_calibration_scale():
    """The placebo must match the treatment's marginal scale, or scale alone
    explains any difference A2 shows.

    The tolerance is derived from the sampling error of the mean rather than
    hard-coded, because a fixed tolerance on a deliberately wide calibration is
    a coin flip: at sigma=3.0 and n=400 the standard error of the mean is 0.15,
    so a 0.3 bound is only two sigma and fails about a quarter of the time
    across six dimensions.
    """
    n = 2000
    cal = make_calibration(scale=3.0)
    blocks = np.stack([tf.placebo_block(make_seq([[0.0, 0.0], [0.2, 0.1]], seed=s),
                                        cal) for s in range(n)])
    sigma = np.asarray(cal["std"])
    assert np.allclose(blocks.std(axis=0), sigma, rtol=0.15)
    assert np.allclose(blocks.mean(axis=0), np.asarray(cal["mean"]),
                       atol=4.0 * float(sigma.max()) / np.sqrt(n))


def test_calibration_falls_back_to_unit_sigma_on_a_constant_dimension():
    blocks = np.zeros((5, tf.BLOCK_DIM), dtype=np.float32)
    cal = tf.compute_placebo_calibration(blocks)
    assert cal["std"] == [1.0] * tf.BLOCK_DIM
    assert cal["n_train_blocks"] == 5


def test_calibration_rejects_a_wrong_shape():
    with pytest.raises(ValueError, match="expected"):
        tf.compute_placebo_calibration(np.zeros((4, 3)))
    with pytest.raises(ValueError, match="zero blocks"):
        tf.compute_placebo_calibration(np.zeros((0, tf.BLOCK_DIM)))


def test_placebo_rejects_a_malformed_calibration():
    with pytest.raises(ValueError, match="6 mean and 6 std"):
        tf.placebo_block(make_seq([[0.0, 0.0]]), {"mean": [0.0], "std": [1.0]})


def test_arm_feature_widths():
    assert tf.ARM_FEATURE_DIM == {"A0": 63, "A1": 69, "A2": 69}
    assert tf.ARMS == ("A0", "A1", "A2")


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[2] / "ml_pipeline" / "datasets"
         / "processed" / "exp_100").is_dir(),
    reason="exp_100 dataset not present")
class TestRealDataset:
    data = Path(__file__).resolve().parents[2] / "ml_pipeline" / "datasets" \
        / "processed" / "exp_100"

    def test_real_blocks_are_informative_and_not_degenerate(self):
        files = sorted(self.data.glob("train/official/*/*.npy"))
        raw = [f for f in files if not tf.is_prenormalized(np.load(f, mmap_mode="r"))]
        blocks = np.stack([tf.wrist_trajectory_block(np.load(f)) for f in raw])
        assert blocks.shape == (681, tf.BLOCK_DIM)
        assert (np.abs(blocks).max(axis=1) > 0).all(), "no block is all-zero"
        assert len(set(map(tuple, np.round(blocks, 4)))) > 0.9 * len(blocks)
        for i in range(tf.BLOCK_DIM):
            assert blocks[:, i].std() > 1e-3, tf.BLOCK_NAMES[i]

    def test_real_dataset_mixes_raw_and_prenormalized_files(self):
        train = sorted(self.data.glob("train/official/*/*.npy"))
        val = sorted(self.data.glob("val/official/*/*.npy"))
        raw_train = [f for f in train if not tf.is_prenormalized(
            np.load(f, mmap_mode="r"))]
        pre_train = [f for f in train if tf.is_prenormalized(
            np.load(f, mmap_mode="r"))]
        pre_val = [f for f in val if tf.is_prenormalized(
            np.load(f, mmap_mode="r"))]
        assert (len(raw_train), len(pre_train), len(pre_val)) == (681, 24, 1)
        assert all(f.name.startswith("nurse_") for f in pre_train)

    def test_prenormalized_files_really_are_already_normalized(self):
        pre = [f for f in sorted(self.data.glob("train/official/NURSE/*.npy"))
               if tf.is_prenormalized(np.load(f, mmap_mode="r"))]
        assert pre
        for f in pre:
            arr = np.load(f).reshape(30, LANDMARKS, 3)
            scale = np.linalg.norm(arr[:, 9] - arr[:, 0], axis=-1)
            assert np.allclose(scale, 1.0, atol=1e-3)
            assert np.allclose(arr[:, 0], 0.0, atol=1e-3)
