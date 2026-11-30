"""API validation / error-case tests (Section D).

These tests document the **actual** current status codes and response bodies
for invalid inputs.  Per the task instructions, no production code is
modified when a test exposes a bug — the test simply records the behaviour.

POST /api/predict cases:
  * fewer than 21 landmarks
  * more than 21 landmarks
  * malformed JSON / missing body
  * invalid mode (rejected by Literal enum → 400)

POST /api/predict_word cases (fewer/more than 30 frames, malformed frame
structure) are covered in ``test_predict_word.py`` to avoid duplication.
"""
import pytest

from app.core.config import SEQ_LEN


# ---------------------------------------------------------------------------
# POST /api/predict — validation errors
# ---------------------------------------------------------------------------

# Canonical 21-zero landmark payload reused across tests
_ZERO_LANDMARKS = [{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(21)]


def test_predict_fewer_than_21_landmarks(client):
    """20 landmarks triggers a pydantic validation error → 400."""
    resp = client.post(
        "/api/predict",
        json={"landmarks": _ZERO_LANDMARKS[:20], "mode": "LETTERS"},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_predict_more_than_21_landmarks(client):
    """22 landmarks triggers a pydantic validation error → 400."""
    resp = client.post(
        "/api/predict",
        json={"landmarks": _ZERO_LANDMARKS + [{"x": 0.0, "y": 0.0, "z": 0.0}], "mode": "LETTERS"},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_predict_malformed_json_body(client):
    """A non-JSON body is silently dropped (get_json(silent=True) → None),
    causing a pydantic 'landmarks required' error → 400."""
    resp = client.post(
        "/api/predict",
        data="this is not json",
        content_type="application/json",
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_predict_no_body(client):
    """A completely missing body yields the same validation error → 400."""
    resp = client.post("/api/predict")
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_predict_invalid_mode(client):
    """An invalid ``mode`` value (e.g. "BOGUS") is rejected by the
    Pydantic schema using ``Literal["LETTERS", "NUMBERS"]`` → 400.

    Previously this was accepted (200) because ``PredictRequest.mode``
    was a plain ``str`` with no enum constraint.  Fixed by using
    ``Literal`` type annotation.
    """
    resp = client.post(
        "/api/predict",
        json={"landmarks": _ZERO_LANDMARKS, "mode": "BOGUS"},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


# ---------------------------------------------------------------------------
# POST /api/predict_word — invalid mode validation
# ---------------------------------------------------------------------------

def test_predict_word_invalid_mode(client):
    """An invalid ``mode`` value in WordPredictRequest is rejected
    by the Pydantic schema using ``Literal`` → 400."""
    resp = client.post(
        "/api/predict_word",
        json={"sequence": [[{"x": 0.0, "y": 0.0, "z": 0.0} for _ in range(21)] for _ in range(30)], "mode": "BOGUS"},
    )
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data



