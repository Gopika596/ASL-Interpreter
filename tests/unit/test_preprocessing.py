"""Unit tests for landmark preprocessing utilities."""
import numpy as np
import pytest

from app.ml.preprocessing import (
    normalize_landmarks,
    pad_sequence,
    extract_features,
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
