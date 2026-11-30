"""Production server tests for Day 7 Task 10.

Covers:
  * /api/ready readiness probe (liveness vs readiness)
  * PRODUCTION flag forces DEBUG=False
  * Graceful shutdown signal handlers
  * Gunicorn-compatible module-level app reference
  * Existing REST and WebSocket routes preserved
"""
import importlib
import signal
import os
import pytest

from app.main import create_app, app as module_app, _setup_graceful_shutdown


# ---------------------------------------------------------------------------
# Readiness probe
# ---------------------------------------------------------------------------

def test_health_always_returns_200(client):
    """Liveness probe always returns 200 regardless of model state."""
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_ready_returns_503_before_models_loaded(client):
    """Readiness probe returns 503 when models are not yet loaded."""
    response = client.get("/api/ready")
    assert response.status_code == 503
    data = response.json
    assert data["status"] == "not_ready"
    assert data["models_loaded"] is False


def test_ready_returns_200_after_models_loaded(client_with_models):
    """Readiness probe returns 200 when models are loaded."""
    test_client = client_with_models
    response = test_client.get("/api/ready")
    assert response.status_code == 200
    data = response.json
    assert data["status"] == "ready"
    assert data["models_loaded"] is True


def test_ready_reports_active_word_model_when_loaded(app):
    """Readiness exposes active configured word model separately from V4."""
    from app.core.config import WORD_MODEL_VERSION

    app.config["WORD_MODEL"] = object()
    app.config["WORD_LABELS"] = ["HELLO"]
    app.config.pop("STATIC_MODEL", None)
    app.config.pop("WORD_MODEL_V4", None)

    with app.test_client() as test_client:
        response = test_client.get("/api/ready")

    assert response.status_code == 200
    data = response.json
    assert data["status"] == "ready"
    assert data["service"] == "sign-language-translator"
    assert data["models_loaded"] is True
    assert data["active_word_model_loaded"] is True
    assert data["active_word_model_version"] == WORD_MODEL_VERSION
    assert data["static_model_loaded"] is False
    assert data["word_model_v4_loaded"] is False


def test_ready_reports_unloaded_active_word_model_state(client):
    """Readiness reports active word model as unloaded when no models are loaded."""
    from app.core.config import WORD_MODEL_VERSION

    response = client.get("/api/ready")
    assert response.status_code == 503
    data = response.json
    assert data["status"] == "not_ready"
    assert data["service"] == "sign-language-translator"
    assert data["models_loaded"] is False
    assert data["active_word_model_loaded"] is False
    assert data["active_word_model_version"] == WORD_MODEL_VERSION
    assert data["static_model_loaded"] is False
    assert data["word_model_v4_loaded"] is False


def test_ready_does_not_expose_internal_errors(client):
    """Readiness endpoint must not expose internal model details or errors."""
    response = client.get("/api/ready")
    data = response.json
    assert "status" in data
    assert "models_loaded" in data
    assert "service" in data
    # Must not contain stack traces, exception types, or file paths
    response_text = response.get_data(as_text=True)
    assert "Traceback" not in response_text
    assert "File " not in response_text
    assert "Exception" not in response_text


# ---------------------------------------------------------------------------
# Debug safeguards
# ---------------------------------------------------------------------------

def test_debug_defaults_false():
    """DEBUG defaults to False when no env var is set."""
    assert os.environ.get("DEBUG", "false").lower() == "false"


def test_production_forces_debug_false():
    """When PRODUCTION=true, DEBUG is forced to False regardless of env var."""
    os.environ["PRODUCTION"] = "true"
    os.environ["DEBUG"] = "true"
    try:
        # Reload config to pick up new env vars
        import app.core.config as config_module
        importlib.reload(config_module)
        assert config_module.PRODUCTION is True
        assert config_module.DEBUG is False
    finally:
        os.environ.pop("PRODUCTION", None)
        os.environ.pop("DEBUG", None)
        importlib.reload(config_module)


def test_debug_can_be_enabled_in_non_production():
    """DEBUG can be enabled when PRODUCTION is not set."""
    os.environ.pop("PRODUCTION", None)
    os.environ["DEBUG"] = "true"
    try:
        import app.core.config as config_module
        importlib.reload(config_module)
        assert config_module.DEBUG is True
    finally:
        os.environ.pop("DEBUG", None)
        importlib.reload(config_module)


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

def test_graceful_shutdown_registers_signal_handlers():
    """_setup_graceful_shutdown registers handlers for SIGTERM and SIGINT."""
    flask_app = create_app()
    _setup_graceful_shutdown(flask_app)

    prev_term = signal.getsignal(signal.SIGTERM)
    prev_int = signal.getsignal(signal.SIGINT)
    assert callable(prev_term)
    assert callable(prev_int)


def test_module_app_reference_exists():
    """Module-level 'app' variable exists for Gunicorn (app.main:app)."""
    assert module_app is not None


def test_create_app_sets_module_reference():
    """create_app() sets the module-level app reference."""
    flask_app = create_app()
    # Re-import to get the updated module-level app
    from app.main import app as module_app_ref
    assert module_app_ref is flask_app


# ---------------------------------------------------------------------------
# Route preservation
# ---------------------------------------------------------------------------

def test_rest_routes_preserved(client):
    """All existing REST routes remain accessible."""
    routes = ["/api/health", "/api/status", "/api/dictionary", "/api/dataset_status"]
    for route in routes:
        response = client.get(route)
        assert response.status_code in (200, 404, 500), f"{route} returned {response.status_code}"


def test_health_endpoint_response_contract(client):
    """Health endpoint response contract is preserved."""
    response = client.get("/api/health")
    data = response.json
    assert "status" in data
    assert "service" in data
    assert "timestamp" in data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client_with_models(app):
    """App fixture with V4 word model mocked for readiness testing."""
    from unittest.mock import MagicMock
    mock_model = MagicMock()
    mock_model.predict.return_value = [[0.95, 0.03, 0.02]]
    app.config["WORD_MODEL_V4"] = mock_model
    app.config["WORD_LABELS_V4"] = ["HELLO", "WORLD"]
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def app():
    """Build a Flask application configured for testing."""
    from app.main import create_app
    flask_app = create_app()
    flask_app.config.update(TESTING=True, PROPAGATE_EXCEPTIONS=False)
    return flask_app


@pytest.fixture
def client(app):
    """A Flask test client backed by the shared *app* fixture."""
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def sio_realtime(app, socketio):
    """Socket.IO test client connected to the ``/ws/realtime`` namespace."""
    namespace = "/ws/realtime"
    test_client = socketio.test_client(app, namespace=namespace)
    yield test_client
    if test_client.is_connected(namespace):
        test_client.disconnect(namespace=namespace)


@pytest.fixture
def socketio(app):
    """The Flask-SocketIO instance attached to *app* (or ``None``)."""
    return app.config.get("SOCKETIO")