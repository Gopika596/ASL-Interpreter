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
def sio_realtime_v4(app, socketio):
    """Socket.IO test client with V4 word model mocked."""
    app.config["WORD_MODEL_V4"] = _FakeV4Model()
    app.config["WORD_LABELS_V4"] = WORD_V4_LABELS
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

