"""Model loading utilities.

Loads Keras models + their label files lazily, swallowing TensorFlow
import noise so the server starts instantly even before any model exists.
"""
from __future__ import annotations

import contextlib
import io
import json
import os

from app.core.config import (
    LABELS_PATH,
    MODEL_PATH,
    WORD_LABELS_PATH,
    WORD_LABELS_PATH_V4,
    WORD_MODEL_PATH,
    WORD_MODEL_PATH_V4,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


def _load_single(path: str, labels_path: str):
    """Load a single Keras model + JSON labels, or return (None, None)."""
    import logging as _logging

    if not (os.path.exists(path) and os.path.exists(labels_path)):
        return None, None
    try:
        # TF prints its native-Windows GPU notice to stderr during import --
        # before any logger can be configured. Swallow just the import chatter.
        with contextlib.redirect_stderr(io.StringIO()):
            from tensorflow import keras

        _logging.getLogger("tensorflow").setLevel(_logging.ERROR)
        model = keras.models.load_model(path)
        with open(labels_path) as f:
            labels = json.load(f)
        logger.info("Loaded model from %s (%d classes)", path, len(labels))
        return model, labels
    except Exception as exc:
        logger.warning("Skipping model %s: %s", path, exc)
        return None, None


def load_static_model():
    """Load the letter/digit classifier. Returns (model, labels) or (None, None)."""
    return _load_single(MODEL_PATH, LABELS_PATH)


def load_word_model():
    """Load the dynamic-word LSTM classifier based on WORD_MODEL_VERSION.
    Returns (model, labels) or (None, None).
    """
    from app.core.config import (
        WORD_MODEL_VERSION,
        WORD_MODEL_PATH,
        WORD_LABELS_PATH,
        WORD_MODEL_PATH_V4,
        WORD_LABELS_PATH_V4,
        WORD_MODEL_PATH_FINAL100,
        WORD_LABELS_PATH_FINAL100,
    )
    if WORD_MODEL_VERSION == "v3_24":
        return _load_single(WORD_MODEL_PATH, WORD_LABELS_PATH)
    elif WORD_MODEL_VERSION == "v4_24":
        return _load_single(WORD_MODEL_PATH_V4, WORD_LABELS_PATH_V4)
    elif WORD_MODEL_VERSION == "final100":
        return _load_single(WORD_MODEL_PATH_FINAL100, WORD_LABELS_PATH_FINAL100)
    else:
        # fallback to v3_24
        return _load_single(WORD_MODEL_PATH, WORD_LABELS_PATH)


def load_word_model_v4():
    """Load the V4 two-hand word model (252-dim features).

    Returns (model, labels) or (None, None) — same contract as
    :func:`load_word_model` so callers can treat them uniformly.
    """
    return _load_single(WORD_MODEL_PATH_V4, WORD_LABELS_PATH_V4)


def load_all_models():
    """Load both models.

    Returns
    -------
    tuple
        ``(static_model, static_labels, word_model, word_labels)``
        where any of the four may be ``None``.
    """
    static = load_static_model()
    words = load_word_model()
    return static[0], static[1], words[0], words[1]
