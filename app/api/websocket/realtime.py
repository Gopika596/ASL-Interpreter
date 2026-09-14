"""WebSocket endpoint for real-time landmark streaming.

Clients send normalized 21-point hand landmarks frame-by-frame; the server
responds with the classified label + confidence.  Falls back to plain JSON
polling when WebSocket is unavailable (e.g. behind a reverse proxy that
does not support upgrade).
"""
from __future__ import annotations

import json

from flask import Blueprint, request
from flask_socketio import emit, join_room

from app.core.config import SEQ_LEN
from app.core.logging import get_logger
from app.ml.inference import predict_frame, predict_word
from app.ml.preprocessing import normalize_sequence

logger = get_logger(__name__)

realtime_bp = Blueprint("realtime", __name__)

# SocketIO instance is created in app/main.py and injected here.
_socketio = None


def init_socketio(socketio):
    """Store the SocketIO instance so event handlers can emit."""
    global _socketio
    _socketio = socketio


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

    @socketio.on("predict_word", namespace="/ws/realtime")
    def ws_predict_word(data):
        """Receive a sequence of landmarks, return word prediction via WebSocket."""
        import numpy as np

        sequence = data.get("sequence")
        if not sequence or len(sequence) != SEQ_LEN:
            emit("error", {"error": f"sequence must be {SEQ_LEN} frames of 21 [x,y,z] points"},
                 namespace="/ws/realtime")
            return

        # Convert each frame to numpy array of shape (21, 3)
        try:
            sequence_np = [np.asarray(frame, dtype=np.float32) for frame in sequence]
        except Exception as e:
            emit("error", {"error": f"invalid sequence: {e}"},
                 namespace="/ws/realtime")
            return

        # We expect each frame to be 21 points
        for frame in sequence_np:
            if frame.shape != (21, 3):
                emit("error", {"error": "each frame must be 21 points"},
                     namespace="/ws/realtime")
                return

        label, conf, word_mode = predict_word(sequence_np)
        emit("prediction_word", {
            "label": label,
            "confidence": round(conf, 4) if conf is not None else 0.0,
            "word_mode": word_mode
        }, namespace="/ws/realtime")