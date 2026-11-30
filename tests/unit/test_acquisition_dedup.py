"""Duplicate-prevention tests for the Day 5 acquisition pipeline.

Two defects were found during the Day 5 pilot and are pinned here:

1. The existing-sequence index hashed .npy FILE bytes (header included) while
   new candidates were hashed as raw array bytes, so the duplicate check could
   never fire.
2. Exact hashing alone cannot catch a re-acquisition of a clip that is already
   stored, because a re-encode changes every byte.

The fingerprint must also survive both stored layouts: normalised (30, 63) and
raw MediaPipe (30, 21, 3).
"""
import numpy as np
import pytest

from ml_pipeline.training.day5 import acquire
from ml_pipeline.training.day5.acquisition_core import sha1_bytes


def seq(seed=0, n=30):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(size=(n, 63)), axis=0).astype(np.float32)


def raw(seed=0, n=30):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 21, 3)).astype(np.float32)


# ------------------------------------------------------------ hashing ------ #
def test_duplicate_index_hashes_array_contents_not_file_bytes(tmp_path):
    """A file written this run must collide with the index built from disk."""
    a = seq(1)
    path = tmp_path / "a.npy"
    np.save(path, a)
    import ml_pipeline.training.day5.acquire as ac
    old = ac.EXISTING_NPY_DIRS
    try:
        ac.EXISTING_NPY_DIRS = [tmp_path]
        index = ac.existing_hashes()
    finally:
        ac.EXISTING_NPY_DIRS = old
    assert sha1_bytes(a.tobytes()) in index
    # the file-bytes hash must NOT be what is stored
    assert sha1_bytes(path.read_bytes()) not in index


# --------------------------------------------------------- fingerprint ----- #
def test_fingerprint_is_deterministic():
    a = seq(2)
    assert acquire.sequence_fingerprint(a) == acquire.sequence_fingerprint(a)


def test_fingerprint_survives_small_noise():
    a = seq(3)
    rng = np.random.default_rng(0)
    noisy = a + rng.normal(0, 0.005, a.shape).astype(np.float32)
    assert acquire.sequence_fingerprint(noisy) == acquire.sequence_fingerprint(a)


def test_fingerprint_separates_different_signs():
    fps = [acquire.sequence_fingerprint(seq(i)) for i in range(6)]
    assert len(set(fps)) == 6


def test_fingerprint_handles_both_stored_layouts():
    """msasl100 stores raw (30,21,3); the day5 tree stores (30,63)."""
    assert isinstance(acquire.sequence_fingerprint(raw(4)), str)
    assert isinstance(acquire.sequence_fingerprint(seq(4)), str)


def test_fingerprint_of_single_frame_sequence_is_safe():
    assert isinstance(acquire.sequence_fingerprint(np.zeros((1, 63), np.float32)), str)


def test_no_false_collisions_across_distinct_signatures():
    fps = {acquire.sequence_fingerprint(seq(i)) for i in range(40)}
    assert len(fps) == 40
