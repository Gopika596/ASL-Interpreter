"""Security helpers: CORS configuration, response headers, and API-key
validation when needed.

This module is intentionally lightweight — it wraps the Flask app with
the security headers and CORS policy defined in the configuration so that
the core application stays focused on translation logic.
"""
import os

from flask import Flask

from app.core.config import CORS_ORIGINS
from app.core.logging import get_logger

logger = get_logger(__name__)


def apply_security(app: Flask) -> None:
    """Attach security middleware to *app* in-place."""
    # --- CORS ---------------------------------------------------------------
    try:
        from flask_cors import CORS
        CORS(app, origins=CORS_ORIGINS, supports_credentials=True)
        logger.info("CORS enabled for origins: %s", CORS_ORIGINS)
    except ImportError:
        logger.warning("flask-cors not installed — CORS not configured")

    # --- Response headers ---------------------------------------------------
    @app.after_request
    def _set_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response


def require_api_key(key: str | None = None) -> bool:
    """Return *True* when *key* matches the configured API key.

    The expected key is read from the ``API_KEY`` environment variable.
    If that variable is unset, the check is skipped (open access).
    """
    expected = os.environ.get("API_KEY")
    if expected is None:
        return True
    if key is None:
        return False
    return key == expected
