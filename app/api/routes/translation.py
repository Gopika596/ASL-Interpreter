"""Translation route blueprint — prediction endpoints.

* ``POST /api/predict``       — single-frame letter/digit prediction
* ``POST /api/predict_word``  — sequence-based word prediction
"""
from __future__ import annotations

import numpy as np
from flask import Blueprint, jsonify, request
from pydantic import ValidationError

from app.core.config import SEQ_LEN
from app.core.logging import get_logger
from app.ml.inference import predict_frame, predict_word
from app.models.schemas import PredictRequest, WordPredictRequest

translation_bp = Blueprint("translation", __name__, url_prefix="/api")
logger = get_logger(__name__)


def _landmarks_to_array(landmarks) -> np.ndarray:
    """Convert a list of LandmarkPoint objects to a (21, 3) float32 array."""
    return np.asarray(
        [[p.x, p.y, p.z] for p in landmarks], dtype=np.float32
    )


@translation_bp.post("/predict")
def predict():
    """Classify a single hand (21 landmarks) into a letter, digit, or gesture."""
    try:
        payload = PredictRequest(**(request.get_json(silent=True) or {}))
    except ValidationError as exc:
        return jsonify(error=str(exc)), 400

    if len(payload.landmarks) != 21:
        return jsonify(error="landmarks must contain exactly 21 points"), 400

    pts = _landmarks_to_array(payload.landmarks)
    label, conf, model_mode = predict_frame(pts, mode=payload.mode)

    return jsonify(
        label=label,
        confidence=round(conf, 4),
        mode=model_mode,
        active_mode=payload.mode,
    )


@translation_bp.post("/predict_word")
def predict_word_route():
    """Classify a sequence of landmark frames as a dynamic word."""
    try:
        payload = WordPredictRequest(**(request.get_json(silent=True) or {}))
    except ValidationError as exc:
        return jsonify(error=str(exc)), 400

    if len(payload.sequence) != SEQ_LEN:
        return jsonify(
            error=f"sequence must be {SEQ_LEN} frames of 21 [x,y,z] points"
        ), 400

    sequence = [_landmarks_to_array(frame) for frame in payload.sequence]
    # Match training: use left hand if available else right hand (single hand)
    # Keep the sequence as a list of frames to match the inference API.
    left_seq = sequence
    # If sequence comes as single hand frames, try to detect; but schema is frames
    # For compatibility, pass as-is (inference will normalize)
    label, conf, word_mode = predict_word(left_seq)

    if word_mode is None:
        return jsonify(error="no word model trained yet"), 503

    return jsonify(label=label, confidence=round(conf, 4), mode=word_mode)

