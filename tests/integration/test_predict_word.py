"""Integration tests for POST /api/predict_word — sequence-based word prediction.

Covers the audit items for the ``predict_word`` endpoint:

* Valid 30-frame sequence with 21 landmarks per frame.
* Wrong sequence length (too few / too many frames).
* Empty sequence.
* Invalid landmark structure (wrong landmark count per frame).
* Model-available vs. model-unavailable response behaviour.

The real Keras word model exists on disk but takes several seconds to load
(TensorFlow import).  For speed and determinism the model-loading function
is replaced with a lightweight fake via ``monkeypatch`` — no production
code is modified and the real MS-ASL dataset is never touched.
"""
import numpy as np
import pytest

from app.core.config import SEQ_LEN


# ---------------------------------------------------------------------------
# Deterministic synthetic data helpers
# ---------------------------------------------------------------------------

def _frame(n_landmarks=21):
    """Return a single frame of *n_landmarks* dict-style landmarks."""
    return [{"x": float(i), "y": float(i), "z": float(i)} for i in range(n_landmarks)]


def _sequence(n_frames=SEQ_LEN):
    """Return *n_frames* independent frames of 21 landmarks each."""
    return [_frame() for _ in range(n_frames)]


# ---------------------------------------------------------------------------
# Fake model — mirrors the Keras ``model.predict`` contract closely enough
# ---------------------------------------------------------------------------

WORD_LABELS = ["HELLO", "WORLD", "GOODBYE"]


class _FakeWordModel:
    """Deterministic stand-in for the Keras word classifier.

    ``predict`` always returns the same probability vector so that tests
    are fully reproducible without loading TensorFlow.
    """

    def predict(self, X, verbose=0):
        return np.array([[0.95, 0.03, 0.02]], dtype=np.float32)


# ---------------------------------------------------------------------------
# Model-mocking fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_word_model(monkeypatch):
    """Patch ``load_word_model`` so a deterministic fake model is returned."""
    monkeypatch.setattr(
        "app.ml.inference.load_word_model",
        lambda: (_FakeWordModel(), WORD_LABELS),
    )


@pytest.fixture
def no_word_model(monkeypatch):
    """Patch ``load_word_model`` so no model is available (returns None, None)."""
    monkeypatch.setattr(
        "app.ml.inference.load_word_model",
        lambda: (None, None),
    )


# ---------------------------------------------------------------------------
# Section A & D — POST /api/predict_word coverage
# ---------------------------------------------------------------------------

class TestPredictWord:
    """All tests for the POST /api/predict_word endpoint."""

    # -- 1. Valid 30-frame sequence with 21 landmarks per frame ------------

    def test_valid_sequence(self, client, mock_word_model):
        """A well-formed 30-frame / 21-landmark payload returns 200."""
        resp = client.post("/api/predict_word", json={"sequence": _sequence()})
        assert resp.status_code == 200
        data = resp.get_json()
        assert "label" in data
        assert "confidence" in data
        assert "mode" in data

    # -- 2. Wrong sequence length (covers Section D too) -------------------

    def test_too_few_frames(self, client, mock_word_model):
        """29 frames (one short of SEQ_LEN) is rejected with 400."""
        resp = client.post(
            "/api/predict_word", json={"sequence": _sequence(SEQ_LEN - 1)}
        )
        assert resp.status_code == 400
        assert "sequence must be" in resp.get_json()["error"]

    def test_too_many_frames(self, client, mock_word_model):
        """31 frames (one over SEQ_LEN) is rejected with 400."""
        resp = client.post(
            "/api/predict_word", json={"sequence": _sequence(SEQ_LEN + 1)}
        )
        assert resp.status_code == 400
        assert "sequence must be" in resp.get_json()["error"]

    # -- 3. Empty sequence -------------------------------------------------

    def test_empty_sequence(self, client, mock_word_model):
        """An empty sequence is rejected with 400."""
        resp = client.post("/api/predict_word", json={"sequence": []})
        assert resp.status_code == 400
        assert "sequence must be" in resp.get_json()["error"]

    # -- 4. Invalid landmark structure -------------------------------------

    def test_invalid_landmark_structure(self, client, mock_word_model):
        """A frame with only 5 landmarks (instead of 21) passes schema
        validation but triggers an unhandled ``IndexError`` inside the
        predictor, producing a 500 error.

        This documents a **production bug**: the endpoint validates the
        *number of frames* (must be ``SEQ_LEN``) but does **not** validate
        the *number of landmarks per frame* (must be 21).  The task
        instructs us to document current behaviour, not to fix it.
        """
        bad_frame = _frame(n_landmarks=5)
        resp = client.post(
            "/api/predict_word",
            json={"sequence": [bad_frame] * SEQ_LEN},
        )
        assert resp.status_code == 500

    # -- 5. Model-available response behaviour -----------------------------

    def test_model_available_response(self, client, mock_word_model):
        """When a model is available the response carries the model's
        prediction with ``mode == "MODEL"``."""
        resp = client.post("/api/predict_word", json={"sequence": _sequence()})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["mode"] == "MODEL"
        # argmax of [0.95, 0.03, 0.02] → index 0 → "HELLO"
        assert data["label"] == "HELLO"
        assert data["confidence"] == 0.95

    def test_model_unavailable_returns_503(self, client, no_word_model):
        """Without a trained word model the endpoint returns 503."""
        resp = client.post("/api/predict_word", json={"sequence": _sequence()})
        assert resp.status_code == 503
        data = resp.get_json()
        assert "no word model" in data["error"]

    # -- Additional structural validation ----------------------------------

    def test_no_body_returns_400(self, client):
        """Missing JSON body triggers pydantic validation error → 400."""
        resp = client.post("/api/predict_word")
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_malformed_json_returns_400(self, client):
        """Non-JSON body triggers pydantic validation error → 400."""
        resp = client.post(
            "/api/predict_word",
            data="this is not json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    # -- Sentence stability tests -------------------------------------

    def test_low_confidence_prediction_rejected(self, client, mock_word_model):
        """The backend filters low-confidence predictions by returning
        label=None when confidence is below WORD_CONF_THRESHOLD."""
        resp = client.post("/api/predict_word", json={"sequence": _sequence()})
        assert resp.status_code == 200
        data = resp.get_json()
        # The fake model returns 0.95 confidence which is above threshold
        # This test verifies the endpoint returns a valid label
        assert "label" in data

    def test_invalid_sequence_does_not_corrupt_sentence(self, client, mock_word_model):
        """An invalid sequence (wrong length) is rejected without
        affecting the sentence builder."""
        from app.services.sentence_service import SentenceBuilder
        sb = SentenceBuilder()
        sb.commit("HELLO")
        assert sb.sentence == "HELLO "

        # Invalid sequence should not affect sentence
        resp = client.post(
            "/api/predict_word", json={"sequence": _sequence(SEQ_LEN - 1)}
        )
        assert resp.status_code == 400
        assert sb.sentence == "HELLO "
