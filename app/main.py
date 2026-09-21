"""ASL Translator — Flask application factory.

Serves the browser frontend, the REST/JSON prediction API, and (optionally)
a WebSocket channel for low-latency real-time landmark streaming.

Run::

    python -m app.main            # starts the server
    python -m app.main --serve    # also serves the frontend UI
"""
from __future__ import annotations

import os
import threading
import webbrowser

from flask import Flask, send_from_directory

from app.core.config import (
    APP_ML_DIR,
    CORS_ORIGINS,
    FRONTEND_DIR,
    HOST,
    PORT,
    DEBUG,
)
from app.core.logging import get_logger, setup_logging
from app.core.security import apply_security

logger = setup_logging()

# Blueprints
from app.api.routes.health import health_bp
from app.api.routes.translation import translation_bp
from app.api.routes.model import model_bp

# Try to import optional WebSocket support
_has_socketio = False
try:
    from flask_socketio import SocketIO
    from app.api.websocket.realtime import register_websocket
    _has_socketio = True
except ImportError:
    SocketIO = None  # type: ignore
    register_websocket = None  # type: ignore
    logger.info("flask-socketio not installed — WebSocket endpoints disabled")


def create_app() -> Flask:
    """Application factory — returns a configured Flask instance."""
    app = Flask(__name__, static_folder=None)
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # no stale caches
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

    # Security headers + CORS
    apply_security(app)

    # Register API blueprints
    app.register_blueprint(health_bp)
    app.register_blueprint(translation_bp)
    app.register_blueprint(model_bp)

    # SocketIO (if available)
    if _has_socketio:
        socketio = SocketIO(
            app,
            cors_allowed_origins=CORS_ORIGINS,
            async_mode="threading",
        )
        register_websocket(app, socketio)
        app.config["SOCKETIO"] = socketio

    # --- Frontend static serving ------------------------------------------
    @app.route("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    # --- MediaPipe hand-landmarker model ----------------------------------
    @app.route("/hand_landmarker.task")
    def hand_landmarker_task():
        """Serve the local MediaPipe hand-landmarker model to the browser."""
        return send_from_directory(APP_ML_DIR, "hand_landmarker.task")

    @app.route("/<path:filename>")
    def frontend_assets(filename):
        return send_from_directory(FRONTEND_DIR, filename)

    # --- Database initialisation ------------------------------------------
    from app.models.database import init_db

    init_db()

    @app.teardown_appcontext
    def close_db(exception=None):
        pass

    logger.info("Flask application created (debug=%s)", DEBUG)
    return app


def load_models_background(app: Flask):
    """Load Keras models in a daemon thread so HTTP binds instantly."""
    def _load():
        from app.ml.model_loader import load_all_models

        static_m, static_l, word_m, word_l = load_all_models()
        from app.ml.model_loader import load_word_model_v4
        word_v4_m, word_v4_l = load_word_model_v4()
        app.config["STATIC_MODEL"] = static_m
        app.config["STATIC_LABELS"] = static_l
        app.config["WORD_MODEL"] = word_m
        app.config["WORD_LABELS"] = word_l
        app.config["WORD_MODEL_V4"] = word_v4_m
        app.config["WORD_LABELS_V4"] = word_v4_l
        if word_v4_m is not None:
            logger.info("[models] V4 word LSTM ready (%d words)", len(word_v4_l or []))
        if static_m is not None:
            logger.info("[models] static classifier ready (%d labels)", len(static_l))
        else:
            logger.info("[models] running in RULES mode (no trained model)")

    t = threading.Thread(target=_load, daemon=True)
    t.start()


def run(host: str = HOST, port: int = PORT, open_browser: bool = True):
    """Create the app and start the Flask development server."""
    app = create_app()

    # Load models in the background
    load_models_background(app)

    if open_browser:
        threading.Timer(
            2.5,
            lambda: webbrowser.open(f"http://127.0.0.1:{port}"),
        ).start()

    logger.info("=" * 60)
    logger.info("ASL TRANSLATOR — WEB SERVER")
    logger.info("Open http://%s:%d in Chrome or Edge", host, port)
    logger.info("=" * 60)

    if _has_socketio and "SOCKETIO" in app.config:
        app.config["SOCKETIO"].run(app, host=host, port=port, debug=DEBUG)
    else:
        app.run(host=host, port=port, debug=DEBUG)


if __name__ == "__main__":
    run()
