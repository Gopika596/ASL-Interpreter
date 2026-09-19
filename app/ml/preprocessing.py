"""Preprocessing: landmark normalization for translation- and
scale-invariance.

The raw MediaPipe output is 21 (x, y, z) tuples.  ``normalize_landmarks``
subtracts the wrist origin and divides by the palm scale so that the same
sign is recognised regardless of hand position or distance from camera.
"""
from __future__ import annotations

import numpy as np

from app.utils.constants import (
    FEATURE_DIM,
    FEATURE_DIM_V4,
    HAND_FEATURES,
    MIDDLE_MCP,
    NUM_HANDS_V4,
    NUM_LANDMARKS,
    WRIST,
)


def normalize_landmarks(pts: np.ndarray) -> np.ndarray:
    """Translation- and scale-invariant features.

    Parameters
    ----------
    pts : np.ndarray
        Shape ``(21, 3)`` — the 21 MediaPipe hand landmarks.
        A flat array of length 63 is also accepted.

    Returns
    -------
    np.ndarray
        Flattened 63-dim feature vector (wrist at origin, palm-scaled).
    """
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(NUM_LANDMARKS, 3)
    pts = pts.astype(np.float32)

    scale = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]) + 1e-6
    norm = (pts - pts[WRIST]) / scale
    return norm.flatten()


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """Normalise a sequence of frames.

    Parameters
    ----------
    seq : np.ndarray
        Shape ``(SEQ_LEN, 21, 3)`` or ``(SEQ_LEN, 63)``.

    Returns
    -------
    np.ndarray
        Shape ``(SEQ_LEN, 63)``.
    """
    seq = np.asarray(seq, dtype=np.float32)
    n = seq.shape[0]
    flat = np.empty((n, FEATURE_DIM), dtype=np.float32)
    for i in range(n):
        flat[i] = normalize_landmarks(seq[i])
    return flat


def pad_sequence(sequence: np.ndarray, max_len: int) -> np.ndarray:
    """Trim or zero-pad a landmark sequence to ``max_len`` frames."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim < 2:
        raise ValueError("sequence must include a frame and feature dimension")
    result = np.zeros((max_len, *sequence.shape[1:]), dtype=np.float32)
    result[: min(len(sequence), max_len)] = sequence[:max_len]
    return result


def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """Return normalized flattened landmark features for a single frame."""
    return normalize_landmarks(landmarks)


def augment(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return original + jittered + mirrored(+jitter) copies (3x data).

    Mirroring flips the x axis; because features are wrist-centered and
    scale-normalized this stays valid and lets either hand be used.
    """
    n = X.shape[0]
    jitter = X + rng.normal(0.0, 0.02, X.shape).astype(np.float32)

    mirrored = X.copy().reshape(n, NUM_LANDMARKS, 3)
    mirrored[..., 0] *= -1.0
    mirrored = mirrored.reshape(n, FEATURE_DIM)
    mirrored = mirrored + rng.normal(0.0, 0.02, (n, FEATURE_DIM)).astype(np.float32)

    return np.vstack([X, jitter.astype(np.float32), mirrored.astype(np.float32)])


def augment_sequence(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Original + jittered + mirrored copies of sequence data."""
    jitter = X + rng.normal(0.0, 0.02, X.shape).astype(np.float32)
    mirrored = X.copy()
    mirrored[..., 0] *= -1.0
    mirrored = mirrored + rng.normal(0.0, 0.02, mirrored.shape).astype(np.float32)
    return np.vstack([X, jitter.astype(np.float32), mirrored.astype(np.float32)])


# --------------------------------------------------------------------------- #
# V4 two-hand feature pipeline                                                 #
# [left_norm(63), right_norm(63), left_delta(63), right_delta(63)] = 252       #
# --------------------------------------------------------------------------- #
def normalize_hand_pts(pts: np.ndarray | None) -> np.ndarray:
    """Normalize a single hand's 21x3 landmarks to a 63-dim vector.

    Uses the same wrist-origin / palm-scale logic as :func:`normalize_landmarks`.
    If *pts* is ``None`` (hand not detected), returns a zero vector so missing
    hands are zero-filled consistently.
    """
    if pts is None:
        return np.zeros(HAND_FEATURES, dtype=np.float32)
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(NUM_LANDMARKS, 3)
    scale = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST]) + 1e-6
    norm = (pts - pts[WRIST]) / scale
    return norm.flatten().astype(np.float32)


def compute_temporal_deltas(normalized_seq: np.ndarray) -> np.ndarray:
    """Frame-to-frame delta of normalized landmarks.

    ``delta[t] = landmarks[t] - landmarks[t-1]``

    The first frame's delta is deterministically zero-filled.

    Parameters
    ----------
    normalized_seq : np.ndarray
        Shape ``(T, 63)`` — normalized landmark features per frame.

    Returns
    -------
    np.ndarray
        Shape ``(T, 63)`` — same layout, first frame all-zeros.
    """
    seq = np.asarray(normalized_seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[1] != HAND_FEATURES:
        raise ValueError(
            f"expected (T, {HAND_FEATURES}), got {seq.shape}"
        )
    deltas = np.zeros_like(seq)           # first frame stays zero
    if seq.shape[0] > 1:
        deltas[1:] = seq[1:] - seq[:-1]
    return deltas


def _normalize_hand_sequence(frames, num_lm: int) -> np.ndarray:
    """Normalize a sequence of one hand's landmarks to (T, 63).

    If *frames* is ``None`` or empty, returns (30, 63) zeros (padded).
    Each individual frame that is all-zero or ``None`` is zero-filled.
    """
    if frames is None:
        return np.zeros((30, HAND_FEATURES), dtype=np.float32)
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == HAND_FEATURES:
        arr = arr.reshape(arr.shape[0], num_lm, 3)
    if arr.ndim != 3 or arr.shape[1] != num_lm or arr.shape[2] != 3:
        return np.zeros((30, HAND_FEATURES), dtype=np.float32)

    n = arr.shape[0]
    out = np.empty((n, HAND_FEATURES), dtype=np.float32)
    for i in range(n):
        frame = arr[i]
        if np.all(frame == 0):
            out[i] = np.zeros(HAND_FEATURES, dtype=np.float32)
        else:
            out[i] = normalize_landmarks(frame)
    return out


def _pad_to_30(seq, num_lm: int) -> np.ndarray:
    """Pad or trim a single-hand sequence to exactly 30 frames."""
    if seq is None:
        return np.zeros((30, num_lm, 3), dtype=np.float32)
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] == HAND_FEATURES:
        arr = arr.reshape(arr.shape[0], num_lm, 3)
    elif arr.ndim == 1:
        arr = arr.reshape(1, num_lm, 3)
    elif arr.ndim != 3 or arr.shape[1] != num_lm or arr.shape[2] != 3:
        return np.zeros((30, num_lm, 3), dtype=np.float32)
    padded = np.zeros((30, num_lm, 3), dtype=np.float32)
    n = min(arr.shape[0], 30)
    padded[:n] = arr[:n]
    return padded


def build_v4_features(left_frames, right_frames) -> np.ndarray:
    """Construct a V4 feature tensor from two-hand landmark sequences.

    Parameters
    ----------
    left_frames, right_frames : array-like
        Raw 3-D landmark arrays of shape ``(T, 21, 3)`` or ``(T, 63)``,
        or ``None`` for a missing hand.

    Returns
    -------
    np.ndarray
        Shape ``(T, 252)`` float32 — for every frame::

            [left_norm(63), right_norm(63), left_delta(63), right_delta(63)]
    """
    left_norm = _normalize_hand_sequence(left_frames, NUM_LANDMARKS)
    right_norm = _normalize_hand_sequence(right_frames, NUM_LANDMARKS)

    left_delta = compute_temporal_deltas(left_norm)
    right_delta = compute_temporal_deltas(right_norm)

    n = left_norm.shape[0]
    features = np.empty((n, FEATURE_DIM_V4), dtype=np.float32)
    features[:, :HAND_FEATURES] = left_norm
    features[:, HAND_FEATURES:2 * HAND_FEATURES] = right_norm
    features[:, 2 * HAND_FEATURES:3 * HAND_FEATURES] = left_delta
    features[:, 3 * HAND_FEATURES:] = right_delta
    return features


def normalize_sequence_v4(left_seq: np.ndarray, right_seq: np.ndarray) -> np.ndarray:
    """Normalise a two-hand landmark sequence to ``(30, 252)``.

    Accepts raw ``(T, 21, 3)`` or ``(T, 63)`` per hand, pads/trims to 30 frames,
    and builds the full V4 feature vector with deltas.

    Parameters
    ----------
    left_seq, right_seq : np.ndarray or None
        Shape ``(T, 21, 3)`` or ``(T, 63)`` for one hand, or ``None``.

    Returns
    -------
    np.ndarray
        Shape ``(30, 252)`` float32.
    """
    left_padded = _pad_to_30(left_seq, NUM_LANDMARKS)
    right_padded = _pad_to_30(right_seq, NUM_LANDMARKS)
    return build_v4_features(left_padded, right_padded)
