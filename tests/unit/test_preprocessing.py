"""Unit tests for landmark preprocessing utilities."""
import numpy as np
import pytest

from app.ml.preprocessing import (
    normalize_landmarks,
    pad_sequence,
    extract_features,
    normalize_sequence_v4,
    build_v4_features,
    compute_temporal_deltas,
    normalize_hand_pts,
)


def test_normalize_landmarks_shape():
    lm = np.random.rand(21, 3).astype(np.float32)
    out = normalize_landmarks(lm)
    assert out.shape == (63,)


def test_normalize_landmarks_zero_centered():
    lm = np.random.rand(21, 3).astype(np.float32)
    out = normalize_landmarks(lm)
    # After normalization, wrist (index 0) should be at origin
    assert np.allclose(out[:3], [0, 0, 0], atol=1e-5)


def test_normalize_landmarks_sequence():
    seq = np.random.rand(30, 21, 3).astype(np.float32)
    from app.ml.preprocessing import normalize_sequence
    out = normalize_sequence(seq)
    assert out.shape == (30, 63)


def test_pad_sequence_short():
    seq = np.random.rand(10, 21, 3).astype(np.float32)
    out = pad_sequence(seq, max_len=30)
    assert out.shape == (30, 21, 3)
    # Padding should be zeros
    assert np.allclose(out[10:], 0)


def test_pad_sequence_long():
    seq = np.random.rand(40, 21, 3).astype(np.float32)
    out = pad_sequence(seq, max_len=30)
    assert out.shape == (30, 21, 3)


def test_pad_sequence_already_correct():
    seq = np.random.rand(30, 21, 3).astype(np.float32)
    out = pad_sequence(seq, max_len=30)
    assert out.shape == (30, 21, 3)


def test_extract_features():
    lm = np.random.rand(21, 3).astype(np.float32)
    feats = extract_features(lm)
    assert isinstance(feats, np.ndarray)
    # Features should be flattened 3D coordinates
    assert feats.shape == (63,)


# ---------------------------------------------------------------------------
# V4 two-hand feature pipeline
# ---------------------------------------------------------------------------

def test_normalize_hand_pts_shape():
    """normalize_hand_pts returns a 63-dim vector."""
    pts = np.random.rand(21, 3).astype(np.float32)
    out = normalize_hand_pts(pts)
    assert out.shape == (63,)
    assert out.dtype == np.float32


def test_normalize_hand_pts_none():
    """normalize_hand_pts returns zeros for None input."""
    out = normalize_hand_pts(None)
    assert out.shape == (63,)
    assert np.allclose(out, 0)


def test_compute_temporal_deltas_shape():
    """compute_temporal_deltas returns (T, 63)."""
    seq = np.random.rand(30, 63).astype(np.float32)
    out = compute_temporal_deltas(seq)
    assert out.shape == (30, 63)
    assert out.dtype == np.float32


def test_compute_temporal_deltas_first_frame_zero():
    """The first frame's delta is deterministically zero-filled."""
    seq = np.random.rand(30, 63).astype(np.float32)
    out = compute_temporal_deltas(seq)
    assert np.allclose(out[0], 0)


def test_compute_temporal_deltas_subsequent_frames():
    """Subsequent deltas are frame[i] - frame[i-1]."""
    seq = np.arange(30 * 63, dtype=np.float32).reshape(30, 63)
    out = compute_temporal_deltas(seq)
    assert np.allclose(out[1:], seq[1:] - seq[:-1])


def test_build_v4_features_shape():
    """build_v4_features returns (T, 252)."""
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    out = build_v4_features(left, right)
    assert out.shape == (30, 252)
    assert out.dtype == np.float32


def test_build_v4_features_blocks():
    """V4 features are structured as [left_norm, right_norm, left_delta, right_delta]."""
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    out = build_v4_features(left, right)
    # First 63 dims: left_norm
    assert out[:, :63].shape == (30, 63)
    # Next 63 dims: right_norm
    assert out[:, 63:126].shape == (30, 63)
    # Next 63 dims: left_delta
    assert out[:, 126:189].shape == (30, 63)
    # Last 63 dims: right_delta
    assert out[:, 189:].shape == (30, 63)


def test_normalize_sequence_v4_shape():
    """normalize_sequence_v4 returns (30, 252)."""
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    out = normalize_sequence_v4(left, right)
    assert out.shape == (30, 252)
    assert out.dtype == np.float32


def test_normalize_sequence_v4_short_sequence():
    """normalize_sequence_v4 pads shorter sequences to 30 frames."""
    left = np.random.rand(10, 21, 3).astype(np.float32)
    right = np.random.rand(10, 21, 3).astype(np.float32)
    out = normalize_sequence_v4(left, right)
    assert out.shape == (30, 252)


def test_normalize_sequence_v4_none_hand():
    """normalize_sequence_v4 handles None for a missing hand."""
    left = np.random.rand(30, 21, 3).astype(np.float32)
    out = normalize_sequence_v4(left, None)
    assert out.shape == (30, 252)


def test_normalize_sequence_v4_none_both():
    """normalize_sequence_v4 with both None returns (30, 252) of zeros.

    Missing hands are zero-filled per the V4 design: each of the four
    blocks (left_norm, right_norm, left_delta, right_delta) must be zero.
    """
    out = normalize_sequence_v4(None, None)
    assert out.shape == (30, 252)
    assert out.dtype == np.float32
    assert np.allclose(out, 0)
    # Verify each of the four 63-dim blocks is zero
    assert np.allclose(out[:, :63], 0)       # left_norm
    assert np.allclose(out[:, 63:126], 0)    # right_norm
    assert np.allclose(out[:, 126:189], 0)   # left_delta
    assert np.allclose(out[:, 189:], 0)      # right_delta


# ---------------------------------------------------------------------------
# V4 temporal inference — shape and no-tile verification
# ---------------------------------------------------------------------------

def test_v4_model_input_shape():
    """normalize_sequence_v4 produces exactly (30, 252) which becomes
    (1, 30, 252) after adding batch dimension.  This is the exact shape
    the V4 Keras model expects.
    """
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    features = normalize_sequence_v4(left, right)
    assert features.shape == (30, 252)
    # Adding batch dimension produces (1, 30, 252)
    batched = features[None, ...]
    assert batched.shape == (1, 30, 252)


def test_v4_no_tile_in_path():
    """Verify that the V4 word inference path does NOT use np.tile.

    The predict_word_v4 function should process real 30-frame sequences
    without tiling a single frame to 30 repetitions.
    """
    import inspect
    from app.ml.inference import predict_word_v4
    source = inspect.getsource(predict_word_v4)
    assert "np.tile" not in source


def test_v4_features_are_not_duplicate_frames():
    """Verify that V4 features are not simply 30 copies of the same frame.

    If np.tile were used, all 30 frames of normalized landmarks would be
    identical.  With real sequences, they should differ.
    """
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    features = normalize_sequence_v4(left, right)
    # Check that not all frames are identical (which would indicate tiling)
    first_frame = features[0]
    all_same = all(np.allclose(f, first_frame) for f in features)
    assert not all_same, "V4 features appear to be duplicate frames (possible np.tile)"


def test_v4_temporal_deltas_are_nonzero():
    """Verify that temporal deltas are computed and not all zeros.

    If the sequence were tiled from a single frame, all deltas would be zero.
    """
    left = np.random.rand(30, 21, 3).astype(np.float32)
    right = np.random.rand(30, 21, 3).astype(np.float32)
    features = normalize_sequence_v4(left, right)
    # The delta blocks (indices 126:189 and 189:252) should have variation
    left_delta_block = features[:, 126:189]
    # At least some deltas should be non-zero
    assert not np.allclose(left_delta_block, 0), "Left deltas are all zero"
