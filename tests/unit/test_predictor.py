"""Unit tests for the rule-based predictor and stabilizer."""

import numpy as np

from app.ml.predictor import GestureStabilizer, classify_rule


def test_predictor_accepts_flat_landmarks():
    landmarks = np.zeros(63, dtype=np.float32)
    assert classify_rule(landmarks, mode="LETTERS") is not None


def test_stabilizer_commits_stable_label_once():
    stabilizer = GestureStabilizer(window=3, votes=3, cooldown=2)
    assert [stabilizer.update("A") for _ in range(3)][-1] == "A"
    assert stabilizer.update("A") is None


# ---------------------------------------------------------------------------
# predict_frame tiling verification
# ---------------------------------------------------------------------------

def test_predict_frame_uses_tile_for_static():
    """predict_frame still uses np.tile for single-frame static prediction.

    This is the intended behavior for static letter/digit classification.
    The V4 word path (predict_word_v4) must NOT use np.tile.
    """
    import inspect
    from app.ml.inference import predict_frame
    source = inspect.getsource(predict_frame)
    assert "np.tile" in source


def test_predict_word_v4_does_not_use_tile():
    """predict_word_v4 must NOT use np.tile for V4 word inference."""
    import inspect
    from app.ml.inference import predict_word_v4
    source = inspect.getsource(predict_word_v4)
    assert "np.tile" not in source


def test_translation_service_predict_word_handles_none_label():
    """TranslationService.predict_word returns None label when
    the model predicts below WORD_CONF_THRESHOLD."""
    from app.services.translation_service import TranslationService
    from unittest.mock import MagicMock

    svc = TranslationService()
    # Mock the word model
    mock_model = MagicMock()
    mock_model.predict.return_value = [[0.5, 0.3, 0.2]]  # conf=0.5 < 0.70
    svc._word_model = mock_model
    svc._word_labels = ["HELLO", "WORLD", "GOODBYE"]

    result = svc.predict_word(([[0]*63]*30, [[1]*63]*30))
    assert result is not None
    assert result["label"] is None  # Below threshold
    assert result["confidence"] == 0.5


def test_translation_service_predict_word_handles_valid_label():
    """TranslationService.predict_word returns a valid label when
    confidence is above WORD_CONF_THRESHOLD."""
    from app.services.translation_service import TranslationService
    from unittest.mock import MagicMock

    svc = TranslationService()
    mock_model = MagicMock()
    mock_model.predict.return_value = [[0.95, 0.03, 0.02]]  # conf=0.95 >= 0.70
    svc._word_model = mock_model
    svc._word_labels = ["HELLO", "WORLD", "GOODBYE"]

    result = svc.predict_word(([[0]*63]*30, [[1]*63]*30))
    assert result is not None
    assert result["label"] == "HELLO"
    assert result["confidence"] == 0.95
