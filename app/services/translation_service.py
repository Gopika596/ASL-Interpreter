"""Translation service — orchestrates landmark -> label -> sentence.

Combines the predictor pipeline (model-based or rule-based) with
smoothing/debauching so the API layer stays thin.
"""
from __future__ import annotations

from app.core.config import (
    COMMIT_VOTES,
    COOLDOWN_FRAMES,
    SMOOTH_WINDOW,
)
from app.ml.inference import predict_frame, predict_word
from app.ml.predictor import GestureStabilizer, classify_rule
from app.ml.preprocessing import normalize_landmarks
from app.services.sentence_service import SentenceBuilder


class TranslationService:
    """High-level facade over the prediction + smoothing pipeline.

    Usage::

        svc = TranslationService()
        result = svc.translate(landmarks_21x3, mode="LETTERS")
        # -> {"label": "A", "confidence": 1.0, "model_mode": "RULES"}

    The service lazily loads Keras models and caches them between calls.
    """

    def __init__(self):
        self._model = None
        self._labels = None
        self._word_model = None
        self._word_labels = None
        self.sentence = SentenceBuilder()
        self.stabilizer = GestureStabilizer(
            window=SMOOTH_WINDOW, votes=COMMIT_VOTES, cooldown=COOLDOWN_FRAMES
        )

    # ------------------------------------------------------------------ #
    # Lazy model access                                                   #
    # ------------------------------------------------------------------ #
    def _ensure_static_model(self):
        if self._model is None:
            from app.ml.model_loader import load_static_model
            self._model, self._labels = load_static_model()

    def _ensure_word_model(self):
        print("DEBUG: _ensure_word_model called")
        if self._word_model is None:
            from app.ml.model_loader import load_word_model
            self._word_model, self._word_labels = load_word_model()
            print("DEBUG: TranslationService loaded word model, labels count:", len(self._word_labels) if self._word_labels else 0)

    @property
    def model_mode(self) -> str:
        """``"MODEL"`` if a trained network is loaded, else ``"RULES"``."""
        self._ensure_static_model()
        return "MODEL" if self._model is not None else "RULES"

    # ------------------------------------------------------------------ #
    # Single-frame translation                                            #
    # ------------------------------------------------------------------ #
    def translate(
        self,
        landmarks,
        mode: str = "LETTERS",
    ) -> dict:
        """Predict a single label from 21 hand landmarks.

        Returns a dict with keys ``label``, ``confidence``, ``model_mode``,
        and ``active_mode``.
        """
        import numpy as np

        feats = normalize_landmarks(landmarks)
        label, conf, model_mode = predict_frame(
            np.asarray(landmarks, dtype=np.float32), mode=mode
        )
        return {
            "label": label,
            "confidence": round(conf, 4),
            "model_mode": model_mode,
            "active_mode": mode,
        }

    def translate_and_commit(
        self,
        landmarks,
        mode: str = "LETTERS",
    ) -> dict:
        """Predict, stabilize, and auto-commit a label into the sentence.

        Returns the same dict as :meth:`translate` but also appends the
        result to the internal sentence builder when the stabilizer commits.
        """
        result = self.translate(landmarks, mode=mode)
        committed = self.stabilizer.update(result["label"])
        if committed:
            self.sentence.append(committed)
        return result

    def reset_stabilizer(self) -> None:
        """Clear the prediction buffer (e.g. when no hand is detected)."""
        self.stabilizer.clear()

    # ------------------------------------------------------------------ #
    # Sequence (dynamic word) translation                                 #
    # ------------------------------------------------------------------ #
    def predict_word(self, sequence: list) -> dict | None:
        """Classify a landmark sequence as a dynamic word.

        Returns ``None`` if no word model is available.
        """
        self._ensure_word_model()
        if self._word_model is None:
            return None
        # sequence is a list of frames, each frame is a list of 21 [x,y,z] points
        label, conf, word_mode = predict_word(
            sequence, model=self._word_model, labels=self._word_labels
        )
        return {
            "label": label,
            "confidence": round(conf, 4) if conf is not None else 0.0,
            "model_mode": word_mode,
            "words": self._word_labels or [],
        }

    @property
    def word_mode(self) -> str | None:
        self._ensure_word_model()
        return "MODEL" if self._word_model is not None else None

    @property
    def supported_words(self) -> list[str]:
        self._ensure_word_model()
        return self._word_labels or []
