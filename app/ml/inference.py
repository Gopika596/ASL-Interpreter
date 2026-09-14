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
from app.ml.model_loader import load_static_model, load_word_model
from app.ml.predictor import FEATURE_DIM, classify_rule
from app.ml.preprocessing import normalize_landmarks, normalize_sequence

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
        probs = model.predict(feats[None, ...], verbose=0)[0]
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
def predict_word(sequence: list):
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
    if len(sequence) != SEQ_LEN:
        raise ValueError(
            f"sequence must be {SEQ_LEN} frames of 21 [x,y,z] points"
        )

    feats = normalize_sequence(np.asarray(sequence, dtype=np.float32))[None, ...]

    model, labels = load_word_model()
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
    return {
        "static_mode": "MODEL" if static_model is not None else "RULES",
        "word_model": "MODEL" if word_model is not None else None,
        "word_labels": word_labels or [],
        "seq_len": SEQ_LEN,
        "conf_threshold": CONF_THRESHOLD,
        "word_conf_threshold": WORD_CONF_THRESHOLD,
    }
