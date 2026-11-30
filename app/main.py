"""ASL Translator — Flask application factory.

Serves the browser frontend, the REST/JSON prediction API, and (optionally)
a WebSocket channel for low-latency real-time landmark streaming.

Run::

    python -m app.main            # starts the server
    python -m app.main --serve    # also serves the frontend UI
"""
from __future__ import annotations

import os
import signal
import threading
import webbrowser
from typing import Any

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
_shutdown_requested = threading.Event()
app: Flask | None = None

# Blueprints
from app.api.routes.health import health_bp
from app.api.routes.translation import translation_bp
from app.api.routes.model import model_bp

# Try to import optional WebSocket support
_has_socketio = False
SocketIO: Any = None
register_websocket: Any = None

try:
    from flask_socketio import SocketIO as _SocketIO
    from app.api.websocket.realtime import register_websocket as _register_websocket
    SocketIO = _SocketIO
    register_websocket = _register_websocket
    _has_socketio = True
except ImportError:
    logger.info("flask-socketio not installed — WebSocket endpoints disabled")


def create_app() -> Flask:
    """Application factory — returns a configured Flask instance."""
    global app
    app = Flask(__name__, static_folder=None)
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0  # no stale caches
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

    # Security headers + CORS
    apply_security(app)

    # Register API blueprints
    app.register_blueprint(health_bp)
    app.register_blueprint(translation_bp)
    app.register_blueprint(model_bp)
    from app.api.routes.upgrade import upgrade_bp
    app.register_blueprint(upgrade_bp)

    # SocketIO (if available)
    if _has_socketio and SocketIO is not None and register_websocket is not None:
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

    @app.route("/pose_landmarker.task")
    def pose_landmarker_task():
        return send_from_directory(APP_ML_DIR, "pose_landmarker.task")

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


def _setup_graceful_shutdown(flask_app: Flask) -> None:
    """Register local-server shutdown handlers without changing Gunicorn's."""
    def handle_shutdown(signum, frame):
        logger.info("Shutdown signal received: %s", signum)
        _shutdown_requested.set()
        socketio = flask_app.config.get("SOCKETIO")
        if socketio is not None:
            try:
                socketio.stop()
            except RuntimeError:
                logger.debug("Socket.IO server was not running during shutdown")
        with flask_app.app_context():
            flask_app.do_teardown_appcontext()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)


def load_models_background(app: Flask):
    """Load Keras models in a daemon thread so HTTP binds instantly."""
    def _load():
        with app.app_context():
            from app.ml.model_loader import load_all_models, load_word_model_v4

            static_m, static_l, word_m, word_l = load_all_models()
            word_v4_m, word_v4_l = load_word_model_v4()

            app.config["STATIC_MODEL"] = static_m
            app.config["STATIC_LABELS"] = static_l
            app.config["WORD_MODEL"] = word_m
            app.config["WORD_LABELS"] = word_l
            app.config["WORD_MODEL_V4"] = word_v4_m
            app.config["WORD_LABELS_V4"] = word_v4_l

            word_v4_count = len(word_v4_l) if word_v4_l is not None else 0
            static_count = len(static_l) if static_l is not None else 0

            if word_v4_m is not None:
                logger.info("[models] V4 word LSTM ready (%d words)", word_v4_count)
            if static_m is not None:
                logger.info("[models] static classifier ready (%d labels)", static_count)
            else:
                logger.info("[models] running in RULES mode (no trained model)")

    t = threading.Thread(target=_load, daemon=True)
    t.start()


def run(host: str = HOST, port: int = PORT, open_browser: bool = True):
    """Create the app and start the Flask development server."""
    flask_app = app or create_app()
    _setup_graceful_shutdown(flask_app)

    if open_browser and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        threading.Timer(
            2.5,
            lambda: webbrowser.open(f"http://127.0.0.1:{port}"),
        ).start()

    logger.info("=" * 60)
    logger.info("ASL TRANSLATOR — WEB SERVER")
    logger.info("Open http://%s:%d in Chrome or Edge", host, port)
    logger.info("=" * 60)

    if _has_socketio and "SOCKETIO" in flask_app.config:
        flask_app.config["SOCKETIO"].run(flask_app, host=host, port=port, debug=DEBUG)
    else:
        flask_app.run(host=host, port=port, debug=DEBUG)


# Gunicorn imports ``app.main:app``; initialize once for WSGI and start lazy
# model loading without delaying the HTTP listener.
app = create_app()
load_models_background(app)


if __name__ == "__main__":
    run()
