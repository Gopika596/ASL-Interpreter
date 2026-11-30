"""Inference: run a single-frame or sequence prediction and return a
label + confidence.

This module ties together model-based prediction (when a trained Keras
network exists) and the built-in rule-based classifier (always available,
no training required).
"""
from __future__ import annotations

import numpy as np

from app.core.config import CONF_THRESHOLD, WORD_CONF_THRESHOLD, SEQ_LEN
from app.core.logging import get_logger
from app.ml.model_loader import load_static_model, load_word_model, load_word_model_v4
from app.ml.predictor import FEATURE_DIM, classify_rule
from app.ml.preprocessing import (
    normalize_landmarks,
    normalize_sequence,
    build_v4_features,
    normalize_sequence_v4,
)

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Single-frame (static letter / digit) inference                               #
# --------------------------------------------------------------------------- #
def predict_frame(landmarks: np.ndarray, mode: str = "LETTERS"):
    """Classify one hand's 21 landmarks.

    Parameters
    ----------
    landmarks : np.ndarray
        Shape (21, 3) or (63,).
    mode : str
        ``"LETTERS"`` or ``"NUMBERS"`` (only used in rule mode).

    Returns
    -------
    tuple
        ``(label, confidence, model_mode)`` where *model_mode* is
        ``"MODEL"`` or ``"RULES"``.
    """
    feats = normalize_landmarks(landmarks)

    model, labels = load_static_model()
    if model is not None and labels is not None:
        seq = np.tile(feats[None, :], (SEQ_LEN, 1)).astype(np.float32)
        probs = model.predict(seq[None, ...], verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        if conf >= CONF_THRESHOLD:
            return str(labels[idx]), conf, "MODEL"
        # Below threshold — fall back to rules for a second opinion
        logger.debug("Model confidence %.2f below threshold %.2f", conf, CONF_THRESHOLD)

    label = classify_rule(feats, mode=mode)
    conf = 1.0 if label else 0.0
    return label, conf, "RULES"


# --------------------------------------------------------------------------- #
# Sequence (dynamic word / phrase) inference                                   #
# --------------------------------------------------------------------------- #
def predict_word(sequence: list, model=None, labels=None):
    """Classify a sequence of landmark frames as a dynamic word.

    Parameters
    ----------
    sequence : list
        ``SEQ_LEN`` frames, each a list of 21 ``[x, y, z]`` points.

    Returns
    -------
    tuple
        ``(label, confidence, word_mode)`` where *word_mode* is ``"MODEL"``
        or ``None``.
    """
    from app.ml.preprocessing import pad_sequence

    # Some service callers supply (left, right) streams. The FINAL100 model
    # is single-hand, so select the present hand without changing its input
    # contract; prefer left when both are present.
    if isinstance(sequence, tuple) and len(sequence) == 2:
        left, right = (np.asarray(hand, dtype=np.float32) for hand in sequence)
        sequence = right if np.allclose(left, 0) and not np.allclose(right, 0) else left

    seq_arr = np.asarray(sequence, dtype=np.float32)
    if seq_arr.size and np.allclose(seq_arr, 0):
        # No hand is not a meaningful 100-class sequence. Keep this guard in
        # shared inference so REST and WebSocket paths behave consistently.
        return None, 0.0, None
    if seq_arr.shape[0] != SEQ_LEN:
        # Trim or zero-pad to match training behavior (pad/truncate to 30)
        seq_arr = pad_sequence(seq_arr, max_len=SEQ_LEN)

    feats = normalize_sequence(seq_arr)[None, ...]

    if model is None or labels is None:
        model, labels = load_word_model()
    if model is None:
        return None, 0.0, None

    probs = model.predict(feats, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    accepted = conf >= WORD_CONF_THRESHOLD or np.isclose(
        conf, WORD_CONF_THRESHOLD, rtol=0.0, atol=1e-7
    )
    label = str(labels[idx]) if accepted else None
    return label, conf, "MODEL"


# --------------------------------------------------------------------------- #
# Sequence (dynamic word / phrase) inference — V4 two-hand (252-dim)          #
# --------------------------------------------------------------------------- #
def predict_word_v4(left_sequence, right_sequence, model=None, labels=None):
    """Classify a two-hand landmark sequence as a dynamic word (V4, 252-dim).

    Parameters
    ----------
    left_sequence, right_sequence : array-like
        Each ``(SEQ_LEN, 21, 3)`` or ``(SEQ_LEN, 63)`` raw landmark arrays.
        ``None`` is accepted for a missing hand.

    Returns
    -------
    tuple
        ``(label, confidence, word_mode)`` where *word_mode* is ``"MODEL"``
        or ``None`` (model not yet trained).
    """
    feats = normalize_sequence_v4(
        np.asarray(left_sequence, dtype=np.float32)
        if left_sequence is not None else None,
        np.asarray(right_sequence, dtype=np.float32)
        if right_sequence is not None else None,
    )[None, ...]  # add batch dim → (1, 30, 252)

    if model is None or labels is None:
        model, labels = load_word_model_v4()
    if model is None:
        return None, 0.0, None

    probs = model.predict(feats, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = str(labels[idx]) if conf >= WORD_CONF_THRESHOLD else None
    return label, conf, "MODEL"


def predict_word_v4_features(features: np.ndarray):
    """Classify pre-built V4 features of shape ``(30, 252)``.

    Convenience for callers that have already run the feature pipeline
    (e.g. the offline trainer or a WebSocket endpoint).

    Returns
    -------
    tuple
        ``(label, confidence, word_mode)``.
    """
    if features.shape != (SEQ_LEN, 252):
        raise ValueError(
            f"expected features shape ({SEQ_LEN}, 252), got {features.shape}"
        )
    feats = np.asarray(features, dtype=np.float32)[None, ...]

    model, labels = load_word_model_v4()
    if model is None:
        return None, 0.0, None

    probs = model.predict(feats, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    label = str(labels[idx]) if conf >= WORD_CONF_THRESHOLD else None
    return label, conf, "MODEL"


# --------------------------------------------------------------------------- #
# Model status – mirrors the old /api/status payload                            #
# --------------------------------------------------------------------------- #
def get_model_status():
    """Return a dict describing the current recognition configuration."""
    static_model, static_labels, word_model, word_labels = (
        load_static_model()[0], load_static_model()[1],
        load_word_model()[0], load_word_model()[1],
    )
    word_model_v4, word_labels_v4 = load_word_model_v4()
    return {
        "static_mode": "MODEL" if static_model is not None else "RULES",
        "word_model": "MODEL" if word_model is not None else None,
        "word_labels": word_labels or [],
        "word_model_v4": "MODEL" if word_model_v4 is not None else None,
        "word_labels_v4": word_labels_v4 or [],
        "seq_len": SEQ_LEN,
        "conf_threshold": CONF_THRESHOLD,
        "word_conf_threshold": WORD_CONF_THRESHOLD,
    }
