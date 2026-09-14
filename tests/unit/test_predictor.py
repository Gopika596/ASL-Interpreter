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
