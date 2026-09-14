"""Confidence service.

Provides helpers to interpret and format confidence values returned by
the predictor, and to decide whether a prediction is trustworthy enough
to commit.
"""
from __future__ import annotations

from app.core.config import CONF_THRESHOLD


def is_confident(label: str | None, confidence: float) -> bool:
    """Return *True* when *label* is non-empty and *confidence* meets
    the configured threshold."""
    if not label:
        return False
    return confidence >= CONF_THRESHOLD


def format_confidence(confidence: float) -> str:
    """Return a human-readable percentage string."""
    return f"{confidence * 100:.0f}%"


def confidence_color(confidence: float) -> tuple[int, int, int]:
    """Map a 0-1 confidence to an OpenCV BGR color (red → amber → green)."""
    if confidence < 0.4:
        return (0, 0, 255)        # red
    if confidence < 0.7:
        return (0, 165, 255)      # orange/amber
    return (0, 255, 0)            # green
