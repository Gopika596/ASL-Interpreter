"""WebSocket endpoint for real-time landmark streaming.

Clients send normalized 21-point hand landmarks frame-by-frame; the server
responds with the classified label + confidence.  Falls back to plain JSON
polling when WebSocket is unavailable (e.g. behind a reverse proxy that
does not support upgrade).
"""
from __future__ import annotations

import time

import numpy as np
from flask import Blueprint, current_app, request
from flask_socketio import emit, join_room

from app.core.config import SEQ_LEN
from app.core.logging import get_logger
from app.ml.inference import predict_frame, predict_word

logger = get_logger(__name__)

realtime_bp = Blueprint("realtime", __name__)

# SocketIO instance is created in app/main.py and injected here.
_socketio = None

# Per-client state: {sid: {"last_prediction": float, "cooldown_until": float}}
_client_state: dict[str, dict] = {}

COOLDOWN_SECONDS = 2.0


def init_socketio(socketio):
    """Store the SocketIO instance so event handlers can emit."""
    global _socketio
    _socketio = socketio


def _is_all_zero_sequence(frames):
    """Return True if every valid frame in the sequence is all-zero.

    Frames with wrong shape are treated as non-zero (validation will
    catch them separately).
    """
    for frame in frames:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.shape != (21, 3):
            return False
        if not np.allclose(arr, 0):
            return False
    return True


def _parse_v4_sequences(data):
    """Validate raw two-hand landmarks before authoritative V4 preprocessing."""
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


def _check_cooldown(sid):
    """Return True if the client is still in cooldown. False otherwise."""
    now = time.time()
    state = _client_state.get(sid)
    if state and state.get("cooldown_until", 0) > now:
        return True
    return False


def _set_cooldown(sid):
    """Set cooldown for the client."""
    _client_state[sid] = {"cooldown_until": time.time() + COOLDOWN_SECONDS}


def _cleanup_client(sid):
    """Remove per-client state on disconnect."""
    _client_state.pop(sid, None)



def register_websocket(app, socketio):
    """Register WebSocket event handlers on the Flask-SocketIO instance."""

    @socketio.on("connect", namespace="/ws/realtime")
    def ws_connect():
        join_room("realtime")
        sid = getattr(request, "sid", None) or "unknown"
        logger.info("WebSocket client connected: %s", sid)
        _client_state[sid] = {"cooldown_until": 0}
        emit("status", {"connected": True}, namespace="/ws/realtime")

    @socketio.on("disconnect", namespace="/ws/realtime")
    def ws_disconnect():
        sid = getattr(request, "sid", None)
        if sid:
            logger.info("WebSocket client disconnected: %s", sid)
            _cleanup_client(sid)

    @socketio.on("predict", namespace="/ws/realtime")
    def ws_predict(data):
        """Receive landmarks, return prediction via WebSocket."""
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
        """Receive two-hand landmarks and return a word prediction using the left hand."""
        sid = getattr(request, "sid", None)
        if not sid:
            return

        # Check cooldown
        if _check_cooldown(sid):
            emit("error", {"error": "prediction cooldown active"},
                 namespace="/ws/realtime")
            return

        # Arm the cooldown for every accepted request
        _set_cooldown(sid)

        try:
            left, right = _parse_v4_sequences(data)
        except (TypeError, ValueError) as exc:
            emit("error", {"error": str(exc)}, namespace="/ws/realtime")
            return

        # A zero sequence means that hand is absent. Single-hand signs are
        # valid, so reject only when neither tracked hand has any landmarks.
        if _is_all_zero_sequence(left) and _is_all_zero_sequence(right):
            emit("error", {"error": "both hand sequences are all zeros — no hand detected"},
                 namespace="/ws/realtime")
            return

        try:
            left_seq = np.asarray(left, dtype=np.float32)
            right_seq = np.asarray(right, dtype=np.float32)
            if left_seq.shape != (SEQ_LEN, 21, 3):
                emit("error", {"error": "left sequence shape mismatch"}, namespace="/ws/realtime")
                return
            if right_seq.shape != (SEQ_LEN, 21, 3):
                emit("error", {"error": "right sequence shape mismatch"}, namespace="/ws/realtime")
                return
            # Use left hand if available, else right hand (to match single-hand training)
            if np.allclose(left_seq, 0) and not np.allclose(right_seq, 0):
                seq_to_use = right_seq
            else:
                seq_to_use = left_seq
            # Convert to list of frames for compatibility
            seq_list = [seq_to_use[i] for i in range(seq_to_use.shape[0])]
            label, conf, word_mode = predict_word(
                seq_list,
                model=current_app.config.get("WORD_MODEL"),
                labels=current_app.config.get("WORD_LABELS"),
            )
        except Exception:
            logger.warning("[ws] word prediction failed for sid %s", sid,
                           exc_info=True)
            emit("error", {"error": "prediction failed"}, namespace="/ws/realtime")
            return

        emit("prediction_word", {
            "label": label,
            "confidence": round(conf, 4) if conf is not None else 0.0,
            "word_mode": word_mode
        }, namespace="/ws/realtime")
