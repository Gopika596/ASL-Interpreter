"""Shared pytest fixtures for the sign-language-translator test suite.

The ``client`` and ``app`` fixtures defined here are *overridden* by the
local fixtures in ``tests/test_api.py`` and ``tests/integration/test_api.py``
(those files pre-date this conftest and keep their own).  All *new* test
modules rely on the shared versions below.

``PROPAGATE_EXCEPTIONS`` is disabled so that unhandled server-side errors
surface as proper HTTP 500 responses (matching production behaviour) rather
than being re-raised in the test process — this lets us assert on the real
status codes the audit asks us to document.
"""
import pytest

from app.main import create_app


@pytest.fixture
def app():
    """Build a Flask application configured for testing."""
    app = create_app()
    app.config.update(TESTING=True, PROPAGATE_EXCEPTIONS=False)
    return app


@pytest.fixture
def client(app):
    """A Flask test client backed by the shared *app* fixture."""
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def socketio(app):
    """The Flask-SocketIO instance attached to *app* (or ``None``)."""
    return app.config.get("SOCKETIO")


@pytest.fixture
def sio_realtime(app, socketio):
    """Socket.IO test client connected to the ``/ws/realtime`` namespace.

    The client is automatically disconnected on teardown.
    """
    namespace = "/ws/realtime"
    test_client = socketio.test_client(app, namespace=namespace)
    yield test_client
    if test_client.is_connected(namespace):
        test_client.disconnect(namespace=namespace)
