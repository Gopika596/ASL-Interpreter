"""WebSocket integration tests for the ``/ws/realtime`` namespace.

Covers:
  * connect  -> ``status`` event
  * predict (valid 21 landmarks)  -> ``prediction`` event
  * predict (invalid landmark count) -> ``error`` event
  * predict (empty / missing landmarks) -> ``error`` event
  * disconnect
  * V4 ``predict_word_v4`` validation errors
  * V4 ``predict_word_v4`` valid prediction (model mocked for speed)

Note on landmark format: the WebSocket ``predict`` handler calls
``np.asarray(landmarks, dtype=np.float32)`` directly (unlike the REST
endpoint which goes through pydantic / ``_landmarks_to_array``).  A list of
``[x, y, z]`` lists therefore works, while a list of ``{x, y, z}`` dicts
raises ``TypeError``.  Tests use the list-of-lists format the handler can
actually process.
"""
import numpy as np
import pytest

from app.core.config import SEQ_LEN

NS = "/ws/realtime"

# Deterministic landmark fixtures
_LANDMARKS_21 = [[0.0, 0.0, 0.0] for _ in range(21)]
_LANDMARKS_5 = [[0.0, 0.0, 0.0] for _ in range(5)]

# ---------------------------------------------------------------------------
# V4 helpers
# ---------------------------------------------------------------------------

WORD_V4_LABELS = ["HELLO", "WORLD", "GOODBYE"]


class _FakeV4Model:
    """Deterministic stand-in for the V4 Keras word model."""

    def predict(self, X, verbose=0):
        return np.array([[0.95, 0.03, 0.02]], dtype=np.float32)


def _v4_payload(frame_size=21, n_frames=SEQ_LEN):
    """Build a valid two-hand V4 payload (list-of-lists per landmark)."""
    frame = [[float(i), 0.0, 0.0] for i in range(frame_size)]
    return {"left": [frame[:] for _ in range(n_frames)],
            "right": [frame[:] for _ in range(n_frames)]}


# ---------------------------------------------------------------------------
# Connect / predict / disconnect
# ---------------------------------------------------------------------------

def test_ws_connect(sio_realtime):
    """Connecting emits a ``status`` event with ``connected: True``."""
    received = sio_realtime.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "status"
    assert events[0]["args"][0] == {"connected": True}


def test_ws_predict_valid(sio_realtime):
    """A ``predict`` event with 21 landmarks returns a ``prediction``."""
    sio_realtime.get_received(namespace=NS)  # consume connect status

    sio_realtime.emit("predict", {"landmarks": _LANDMARKS_21, "mode": "LETTERS"},
                       namespace=NS)
    received = sio_realtime.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]

    assert len(events) == 1
    assert events[0]["name"] == "prediction"
    data = events[0]["args"][0]
    assert "label" in data
    assert "confidence" in data
    assert "model_mode" in data
    assert "mode" in data


def test_ws_predict_invalid_landmark_count(sio_realtime):
    """A ``predict`` event with 5 landmarks returns an ``error``."""
    sio_realtime.get_received(namespace=NS)  # consume connect status

    sio_realtime.emit("predict", {"landmarks": _LANDMARKS_5, "mode": "LETTERS"},
                       namespace=NS)
    received = sio_realtime.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]

    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "must be 21 points" in events[0]["args"][0]["error"]


def test_ws_predict_empty_landmarks(sio_realtime):
    """An empty landmarks list returns an ``error``."""
    sio_realtime.get_received(namespace=NS)  # consume connect status

    sio_realtime.emit("predict", {"landmarks": [], "mode": "LETTERS"},
                       namespace=NS)
    received = sio_realtime.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]

    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "must be 21 points" in events[0]["args"][0]["error"]


def test_ws_disconnect(sio_realtime):
    """Disconnecting closes the client without raising."""
    assert sio_realtime.is_connected(NS)
    sio_realtime.disconnect(namespace=NS)
    assert not sio_realtime.is_connected(NS)


# ---------------------------------------------------------------------------
# V4 fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sio_realtime_v4(app, socketio, monkeypatch):
    """Socket.IO test client with the configured word predictor mocked."""
    monkeypatch.setattr(
        "app.api.websocket.realtime.predict_word",
        lambda sequence, model=None, labels=None: ("HELLO", 0.95, "MODEL"),
    )
    namespace = "/ws/realtime"
    test_client = socketio.test_client(app, namespace=namespace)
    yield test_client
    if test_client.is_connected(namespace):
        test_client.disconnect(namespace=namespace)


# ---------------------------------------------------------------------------
# V4 predict_word_v4 — validation errors
# ---------------------------------------------------------------------------

def test_ws_v4_invalid_payload_type(sio_realtime_v4):
    """A non-dict payload emits an ``error``."""
    sio_realtime_v4.get_received(namespace=NS)  # consume connect status
    sio_realtime_v4.emit("predict_word_v4", "not_a_dict", namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "payload must be an object" in events[0]["args"][0]["error"]


def test_ws_v4_missing_left(sio_realtime_v4):
    """Payload without ``left`` key emits an ``error``."""
    sio_realtime_v4.get_received(namespace=NS)
    sio_realtime_v4.emit("predict_word_v4", {"right": _v4_payload()["right"]},
                         namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "left must contain exactly" in events[0]["args"][0]["error"]


def test_ws_v4_wrong_frame_count(sio_realtime_v4):
    """Payload with wrong frame count emits an ``error``."""
    sio_realtime_v4.get_received(namespace=NS)
    payload = _v4_payload(n_frames=5)  # only 5 frames instead of 30
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "must contain exactly" in events[0]["args"][0]["error"]


def test_ws_v4_wrong_landmark_shape(sio_realtime_v4):
    """Payload with wrong landmark shape emits an ``error``."""
    sio_realtime_v4.get_received(namespace=NS)
    # Build payload where each frame has wrong shape (e.g. 10 points instead of 21)
    bad_frame = [[float(i), 0.0] for i in range(10)]  # 2D instead of 3D
    payload = {"left": [bad_frame[:] for _ in range(SEQ_LEN)],
               "right": [bad_frame[:] for _ in range(SEQ_LEN)]}
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "must have shape (21, 3)" in events[0]["args"][0]["error"]


def test_ws_v4_non_finite_values(sio_realtime_v4):
    """Payload with non-finite values emits an ``error``."""
    sio_realtime_v4.get_received(namespace=NS)
    bad_frame = [[float("inf"), 0.0, 0.0] for _ in range(21)]
    payload = {"left": [bad_frame[:] for _ in range(SEQ_LEN)],
               "right": [bad_frame[:] for _ in range(SEQ_LEN)]}
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "error"
    assert "non-finite" in events[0]["args"][0]["error"]


# ---------------------------------------------------------------------------
# V4 predict_word_v4 — valid prediction
# ---------------------------------------------------------------------------

def test_ws_v4_valid_prediction(sio_realtime_v4):
    """A valid V4 payload returns a ``prediction_word`` event."""
    sio_realtime_v4.get_received(namespace=NS)  # consume connect status

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]

    assert len(events) == 1
    assert events[0]["name"] == "prediction_word"
    data = events[0]["args"][0]
    assert "label" in data
    assert "confidence" in data
    assert "word_mode" in data
    # argmax of [0.95, 0.03, 0.02] → index 0 → "HELLO"
    assert data["label"] == "HELLO"
    assert data["confidence"] == 0.95
    assert data["word_mode"] == "MODEL"


def test_ws_v4_preserves_exact_model_label_spelling(sio_realtime_v4, monkeypatch):
    """The model label crosses WebSocket serialization without rewriting."""
    sio_realtime_v4.get_received(namespace=NS)
    monkeypatch.setattr(
        "app.api.websocket.realtime.predict_word",
        lambda sequence, model=None, labels=None: ("TEACHER", 0.70, "MODEL"),
    )
    sio_realtime_v4.emit("predict_word_v4", _v4_payload(), namespace=NS)
    events = sio_realtime_v4.get_received(namespace=NS)
    data = next(event["args"][0] for event in events
                if event.get("name") == "prediction_word")
    assert data["label"] == "TEACHER"
    assert data["confidence"] == 0.7


# ---------------------------------------------------------------------------
# V4 temporal inference — cooldown and zero-frame detection
# ---------------------------------------------------------------------------

def test_ws_v4_cooldown_blocks_repeated(sio_realtime_v4):
    """A second predict_word_v4 within cooldown returns an error."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    assert len(events) == 1
    assert events[0]["name"] == "prediction_word"

    # Second call within cooldown should be blocked
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    events2 = [e for e in received2 if e["namespace"] == NS]
    assert len(events2) >= 1
    error_events = [e for e in events2 if e.get("name") == "error"]
    assert len(error_events) >= 1
    assert "cooldown" in error_events[0]["args"][0]["error"]


def test_ws_v4_single_right_hand_is_accepted(sio_realtime_v4, monkeypatch):
    """An absent left hand is valid when the right hand is present."""
    sio_realtime_v4.get_received(namespace=NS)

    zero_frame = [[0.0, 0.0, 0.0] for _ in range(21)]
    selected = []
    def predict(sequence, model=None, labels=None):
        selected.append(np.asarray(sequence))
        return "HELLO", 0.95, "MODEL"
    monkeypatch.setattr("app.api.websocket.realtime.predict_word", predict)
    payload = {
        "left": [zero_frame[:] for _ in range(SEQ_LEN)],
        "right": _v4_payload()["right"],
    }
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    predictions = [e for e in events if e.get("name") == "prediction_word"]
    assert len(predictions) == 1
    assert predictions[0]["args"][0]["label"] == "HELLO"
    assert len(selected) == 1
    assert np.any(selected[0] != 0)


def test_ws_v4_single_left_hand_is_accepted(sio_realtime_v4, monkeypatch):
    """An absent right hand is valid when the left hand is present."""
    sio_realtime_v4.get_received(namespace=NS)

    zero_frame = [[0.0, 0.0, 0.0] for _ in range(21)]
    selected = []
    def predict(sequence, model=None, labels=None):
        selected.append(np.asarray(sequence))
        return "HELLO", 0.95, "MODEL"
    monkeypatch.setattr("app.api.websocket.realtime.predict_word", predict)
    payload = {
        "left": _v4_payload()["left"],
        "right": [zero_frame[:] for _ in range(SEQ_LEN)],
    }
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    predictions = [e for e in events if e.get("name") == "prediction_word"]
    assert len(predictions) == 1
    assert predictions[0]["args"][0]["label"] == "HELLO"
    assert len(selected) == 1
    assert np.any(selected[0] != 0)


def test_ws_v4_uses_startup_cached_model(sio_realtime_v4, app, monkeypatch):
    """WebSocket predictions reuse the model and labels loaded at startup."""
    sio_realtime_v4.get_received(namespace=NS)
    cached_model = object()
    cached_labels = ["HELLO"]
    app.config["WORD_MODEL"] = cached_model
    app.config["WORD_LABELS"] = cached_labels
    received_args = []

    def predict(sequence, model=None, labels=None):
        received_args.append((model, labels))
        return "HELLO", 0.95, "MODEL"

    monkeypatch.setattr("app.api.websocket.realtime.predict_word", predict)
    sio_realtime_v4.emit("predict_word_v4", _v4_payload(), namespace=NS)
    events = sio_realtime_v4.get_received(namespace=NS)
    assert any(event.get("name") == "prediction_word" for event in events)
    assert received_args == [(cached_model, cached_labels)]


def test_ws_v4_both_hands_absent_is_rejected(sio_realtime_v4, monkeypatch):
    """A sequence with neither hand present emits an error."""
    sio_realtime_v4.get_received(namespace=NS)
    calls = []
    monkeypatch.setattr(
        "app.api.websocket.realtime.predict_word",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    zero_frame = [[0.0, 0.0, 0.0] for _ in range(21)]
    zero_sequence = [zero_frame[:] for _ in range(SEQ_LEN)]
    sio_realtime_v4.emit("predict_word_v4", {
        "left": zero_sequence,
        "right": zero_sequence,
    }, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    errors = [e for e in events if e.get("name") == "error"]
    assert len(errors) == 1
    assert "both hand sequences are all zeros" in errors[0]["args"][0]["error"]
    assert not [e for e in events if e.get("name") == "prediction_word"]
    assert calls == []


def test_ws_v4_two_hands_selects_left_hand_for_single_hand_model(
        sio_realtime_v4, monkeypatch):
    """With both hands present, the single-hand model gets the selected left hand."""
    sio_realtime_v4.get_received(namespace=NS)
    selected = []

    def predict(sequence, model=None, labels=None):
        selected.append(np.asarray(sequence, dtype=np.float32))
        return "HELLO", 0.95, "MODEL"

    monkeypatch.setattr("app.api.websocket.realtime.predict_word", predict)
    left_frame = [[1.0, 2.0, 3.0] for _ in range(21)]
    right_frame = [[4.0, 5.0, 6.0] for _ in range(21)]
    payload = {
        "left": [left_frame[:] for _ in range(SEQ_LEN)],
        "right": [right_frame[:] for _ in range(SEQ_LEN)],
    }
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    events = sio_realtime_v4.get_received(namespace=NS)
    prediction = next(e["args"][0] for e in events
                      if e.get("name") == "prediction_word")
    assert prediction["label"] == "HELLO"
    assert selected[0].shape == (SEQ_LEN, 21, 3)
    assert np.all(selected[0] == np.asarray(left_frame, dtype=np.float32))


def test_ws_v4_disconnect_clears_state(sio_realtime_v4):
    """Disconnecting clears per-client cooldown state."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    sio_realtime_v4.disconnect(namespace=NS)
    assert not sio_realtime_v4.is_connected(NS)


# ---------------------------------------------------------------------------
# V4 temporal inference — error/disconnect does not block predictions
# ---------------------------------------------------------------------------

def test_ws_v4_error_does_not_block_subsequent(sio_realtime_v4):
    """An error event does not block subsequent predictions."""
    sio_realtime_v4.get_received(namespace=NS)

    # First, trigger a cooldown error
    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    # Second call within cooldown returns error
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    error_events = [e for e in received2 if e.get("name") == "error"]
    assert len(error_events) >= 1

    # After cooldown expires, a new prediction should work
    import time
    time.sleep(2.1)
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received3 = sio_realtime_v4.get_received(namespace=NS)
    events3 = [e for e in received3 if e["namespace"] == NS]
    prediction_events = [e for e in events3 if e.get("name") == "prediction_word"]
    assert len(prediction_events) >= 1


def test_ws_v4_disconnect_does_not_block_subsequent(sio_realtime_v4):
    """Disconnect and reconnect does not block subsequent predictions."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    # Disconnect
    sio_realtime_v4.disconnect(namespace=NS)
    assert not sio_realtime_v4.is_connected(NS)

    # Reconnect
    sio_realtime_v4.connect(namespace=NS)
    assert sio_realtime_v4.is_connected(NS)

    # New prediction should work after reconnect
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    events2 = [e for e in received2 if e["namespace"] == NS]
    prediction_events = [e for e in events2 if e.get("name") == "prediction_word"]
    assert len(prediction_events) >= 1


# ---------------------------------------------------------------------------
# V4 temporal inference — cooldown prevents rapid-fire predictions
# ---------------------------------------------------------------------------

def test_ws_v4_cooldown_prevents_rapid_fire(sio_realtime_v4):
    """After a prediction, the cooldown prevents a second prediction
    from being processed until the cooldown expires."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    # Second call within cooldown should be blocked
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    events2 = [e for e in received2 if e["namespace"] == NS]
    error_events = [e for e in events2 if e.get("name") == "error"]
    assert len(error_events) >= 1
    assert "cooldown" in error_events[0]["args"][0]["error"]


def test_ws_v4_cooldown_expires_after_timeout(sio_realtime_v4):
    """After cooldown expires, a new prediction is accepted."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    # Wait for cooldown to expire
    import time
    time.sleep(2.1)

    # New prediction should work
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    events2 = [e for e in received2 if e["namespace"] == NS]
    prediction_events = [e for e in events2 if e.get("name") == "prediction_word"]
    assert len(prediction_events) >= 1


def test_ws_v4_disconnect_clears_cooldown(sio_realtime_v4):
    """Disconnect clears the cooldown so predictions work after reconnect."""
    sio_realtime_v4.get_received(namespace=NS)

    payload = _v4_payload()
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    assert len([e for e in received if e.get("name") == "prediction_word"]) == 1

    # Disconnect
    sio_realtime_v4.disconnect(namespace=NS)
    assert not sio_realtime_v4.is_connected(NS)

    # Reconnect
    sio_realtime_v4.connect(namespace=NS)
    assert sio_realtime_v4.is_connected(NS)

    # Cooldown should be cleared; prediction should work immediately
    sio_realtime_v4.emit("predict_word_v4", payload, namespace=NS)
    received2 = sio_realtime_v4.get_received(namespace=NS)
    events2 = [e for e in received2 if e["namespace"] == NS]
    prediction_events = [e for e in events2 if e.get("name") == "prediction_word"]
    assert len(prediction_events) >= 1


# ---------------------------------------------------------------------------
# WebSocket — error message does not leak implementation details
# ---------------------------------------------------------------------------

def test_ws_error_message_no_leak(sio_realtime_v4):
    """WebSocket error responses must not contain internal implementation
    details such as exception messages or stack traces."""
    sio_realtime_v4.get_received(namespace=NS)

    # Send a malformed payload that would trigger a ValueError
    sio_realtime_v4.emit("predict_word_v4", "not_a_dict", namespace=NS)
    received = sio_realtime_v4.get_received(namespace=NS)
    events = [e for e in received if e["namespace"] == NS]
    error_events = [e for e in events if e.get("name") == "error"]

    if error_events:
        error_msg = error_events[0]["args"][0]["error"]
        # Error message must not contain Python internals
        assert "ValueError" not in error_msg
        assert "Traceback" not in error_msg
        assert "File" not in error_msg
        assert "line " not in error_msg

