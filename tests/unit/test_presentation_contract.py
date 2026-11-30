"""FINAL100 model-label and confidence gate contract checks."""
import json
from pathlib import Path

import numpy as np
import pytest

from app.core.config import WORD_CONF_THRESHOLD
from app.ml.inference import predict_word

ROOT = Path(__file__).resolve().parents[2]


def test_all_model_indices_match_manifest_vocabulary_and_training_order():
    labels = json.loads(
        (ROOT / "ml_pipeline/models/final100/word_labels.json").read_text()
    )
    manifest = json.loads(
        (ROOT / "ml_pipeline/datasets/manifests/msasl100.json").read_text()
    )
    vocabulary = manifest["vocabulary"]
    assert len(labels) == len(set(labels)) == 100
    assert sorted(item["label"] for item in vocabulary) == list(range(100))
    assert set(labels) == {item["directory"] for item in vocabulary}
    # The LSTM was trained using sorted class directories, independent of the
    # source corpus's original `label` ids; word_labels.json is that output map.
    assert labels == sorted(item["directory"] for item in vocabulary)


def test_word_confidence_gate_is_validation_selected_threshold():
    assert WORD_CONF_THRESHOLD == 0.70


class _FixedProbabilityModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray([probabilities], dtype=np.float32)

    def predict(self, features, verbose=0):
        return self.probabilities


def test_word_label_is_accepted_at_selected_threshold_and_rejected_below():
    sequence = np.ones((30, 21, 3), dtype=np.float32)
    labels = json.loads(
        (ROOT / "ml_pipeline/models/final100/word_labels.json").read_text()
    )
    teacher = labels.index("TEACHER")
    another = labels.index("AGAIN")
    accepted_probs = np.zeros(100, dtype=np.float32)
    accepted_probs[teacher], accepted_probs[another] = 0.70, 0.30
    rejected_probs = accepted_probs.copy()
    rejected_probs[teacher], rejected_probs[another] = 0.699, 0.301
    accepted = predict_word(
        sequence, model=_FixedProbabilityModel(accepted_probs), labels=labels
    )
    rejected = predict_word(
        sequence, model=_FixedProbabilityModel(rejected_probs), labels=labels
    )
    assert accepted[0] == "TEACHER"
    assert accepted[1] == pytest.approx(0.70)
    assert accepted[2] == "MODEL"
    assert rejected[0] is None
    assert rejected[2] == "MODEL"


def test_all_zero_word_sequence_is_rejected_before_model_inference():
    class NeverPredictModel:
        def predict(self, features, verbose=0):
            raise AssertionError("no-hand sequence must not reach the model")

    labels = json.loads(
        (ROOT / "ml_pipeline/models/final100/word_labels.json").read_text()
    )
    result = predict_word(
        np.zeros((30, 21, 3), dtype=np.float32),
        model=NeverPredictModel(),
        labels=labels,
    )
    assert result == (None, 0.0, None)
