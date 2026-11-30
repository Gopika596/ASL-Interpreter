"""Health-check route blueprint.

Provides two endpoints:
- ``GET /api/health``  — liveness probe (always returns 200)
- ``GET /api/ready``   — readiness probe (returns 503 until models are loaded)
"""
from __future__ import annotations

from flask import Blueprint, current_app, has_app_context, jsonify

from app.core.config import WORD_MODEL_VERSION

health_bp = Blueprint("health", __name__, url_prefix="/api")


@health_bp.get("/health")
def health():
    """Simple liveness probe — returns 200 OK with a timestamp."""
    from datetime import datetime, timezone

    return jsonify(
        status="ok",
        service="sign-language-translator",
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@health_bp.get("/ready")
def ready():
    """Readiness probe — returns 200 when models are loaded, 503 otherwise.

    Preserves existing response fields and reports additive model-availability
    details without exposing internal paths or errors.
    """
    active_word_model_loaded = False
    static_model_loaded = False
    word_model_v4_loaded = False

    if has_app_context():
        active_word_model_loaded = current_app.config.get("WORD_MODEL") is not None
        static_model_loaded = current_app.config.get("STATIC_MODEL") is not None
        word_model_v4_loaded = current_app.config.get("WORD_MODEL_V4") is not None

    models_loaded = (
        active_word_model_loaded or static_model_loaded or word_model_v4_loaded
    )
    payload = {
        "status": "ready" if models_loaded else "not_ready",
        "service": "sign-language-translator",
        "models_loaded": models_loaded,
        "active_word_model_loaded": active_word_model_loaded,
        "active_word_model_version": WORD_MODEL_VERSION,
        "static_model_loaded": static_model_loaded,
        "word_model_v4_loaded": word_model_v4_loaded,
    }
    if models_loaded:
        return jsonify(payload)
    return jsonify(payload), 503
