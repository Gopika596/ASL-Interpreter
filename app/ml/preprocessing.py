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
    MIDDLE_MCP,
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
