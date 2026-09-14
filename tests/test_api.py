"""Integration tests for the Flask application.

Exercises the real HTTP API exposed by ``app.main.create_app``.  This project is
a Flask application (see ``app/main.py``), so the tests use Flask's own test
client rather than Starlette's ``TestClient`` (which is not installed).
"""
import pytest

from app.main import create_app


@pytest.fixture
def client():
    """Build the app fresh and yield a Flask test client."""
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


def test_health_check(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.get_json()["status"] == "ok"


def test_status_endpoint(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.get_json()
    assert "word_mode" in data
    assert "words" in data


def test_translate_letters(client):
    r = client.post("/api/predict", json={
        "landmarks": [{"x": 0.0, "y": 0.0, "z": 0.0}] * 21,
        "mode": "LETTERS",
    })
    assert r.status_code == 200
    data = r.get_json()
    assert "label" in data
    assert "confidence" in data


def test_translate_numbers(client):
    r = client.post("/api/predict", json={
        "landmarks": [{"x": 0.0, "y": 0.0, "z": 0.0}] * 21,
        "mode": "NUMBERS",
    })
    assert r.status_code == 200
    data = r.get_json()
    assert "label" in data


def test_get_model_info(client):
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.get_json()
    assert "mode" in data
    assert "word_mode" in data


def test_get_supported_words(client):
    r = client.get("/api/dictionary")
    assert r.status_code == 200
    data = r.get_json()
    assert "signs" in data
    assert isinstance(data["signs"], list)
    assert len(data["signs"]) > 0
