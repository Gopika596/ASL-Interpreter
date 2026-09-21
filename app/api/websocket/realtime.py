"""WebSocket endpoint for real-time landmark streaming.

Clients send normalized 21-point hand landmarks frame-by-frame; the server
responds with the classified label + confidence.  Falls back to plain JSON
polling when WebSocket is unavailable (e.g. behind a reverse proxy that
does not support upgrade).
"""
from __future__ import annotations

from flask import Blueprint, current_app, has_app_context, request
from flask_socketio import emit, join_room

from app.core.config import SEQ_LEN
from app.core.logging import get_logger
from app.ml.inference import predict_frame, predict_word_v4

logger = get_logger(__name__)

realtime_bp = Blueprint("realtime", __name__)

# SocketIO instance is created in app/main.py and injected here.
_socketio = None


def init_socketio(socketio):
    """Store the SocketIO instance so event handlers can emit."""
    global _socketio
    _socketio = socketio


def _parse_v4_sequences(data):
    """Validate raw two-hand landmarks before authoritative V4 preprocessing."""
    import numpy as np

    if not isinstance(data, dict):
        raise ValueError("payload must be an object")
    parsed = {}
    for side in ("left", "right"):
        sequence = data.get(side)
        if not isinstance(sequence, list) or len(sequence) != SEQ_LEN:
            raise ValueError(f"{side} must contain exactly {SEQ_LEN} frames")
        frames = []
        for frame in sequence:
            array = np.asarray(frame, dtype=np.float32)
            if array.shape != (21, 3):
                raise ValueError(f"each {side} frame must have shape (21, 3)")
            if not np.isfinite(array).all():
                raise ValueError(f"{side} contains non-finite landmark values")
            frames.append(array)
        parsed[side] = frames
    return parsed["left"], parsed["right"]


def _predict_v4_payload(data):
    """Validate a V4 payload and route it through the existing V4 predictor."""
    left, right = _parse_v4_sequences(data)
    cached_model = current_app.config.get("WORD_MODEL_V4") if has_app_context() else None
    cached_labels = current_app.config.get("WORD_LABELS_V4") if has_app_context() else None
    return predict_word_v4(left, right, model=cached_model, labels=cached_labels)


def register_websocket(app, socketio):
    """Register WebSocket event handlers on the Flask-SocketIO instance."""

    @socketio.on("connect", namespace="/ws/realtime")
    def ws_connect():
        join_room("realtime")
        logger.info("WebSocket client connected: %s", request.sid)
        emit("status", {"connected": True}, namespace="/ws/realtime")

    @socketio.on("disconnect", namespace="/ws/realtime")
    def ws_disconnect():
        logger.info("WebSocket client disconnected: %s", request.sid)

    @socketio.on("predict", namespace="/ws/realtime")
    def ws_predict(data):
        """Receive landmarks, return prediction via WebSocket."""
        from app.ml.inference import predict_frame

        import numpy as np

        landmarks = data.get("landmarks")
        if not landmarks or len(landmarks) != 21:
            emit("error", {"error": "landmarks must be 21 points"},
                 namespace="/ws/realtime")
            return

        mode = (data.get("mode") or "LETTERS").upper()
        pts = np.asarray(landmarks, dtype=np.float32)
        label, conf, model_mode = predict_frame(pts, mode=mode)

        emit("prediction", {
            "label": label,
            "confidence": round(conf, 4),
            "model_mode": model_mode,
            "mode": mode,
        }, namespace="/ws/realtime")

    @socketio.on("predict_word_v4", namespace="/ws/realtime")
    def ws_predict_word_v4(data):
        """Receive two-hand landmarks and return a V4 word prediction."""
        try:
            label, conf, word_mode = _predict_v4_payload(data)
        except (TypeError, ValueError) as exc:
            emit("error", {"error": str(exc)}, namespace="/ws/realtime")
            return
        emit("prediction_word", {
            "label": label,
            "confidence": round(conf, 4) if conf is not None else 0.0,
            "word_mode": word_mode
        }, namespace="/ws/realtime")