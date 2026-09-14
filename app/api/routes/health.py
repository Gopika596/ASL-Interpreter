"""Health-check route blueprint."""
from __future__ import annotations

from flask import Blueprint, jsonify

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
