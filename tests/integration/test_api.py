"""Integration tests for the production Flask application."""

import pytest

from app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_status_endpoint(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    assert "word_mode" in response.json
    assert "words" in response.json


@pytest.mark.parametrize("mode", ["LETTERS", "NUMBERS"])
def test_predict_endpoint(client, mode):
    response = client.post(
        "/api/predict",
        json={
            "landmarks": [{"x": 0.0, "y": 0.0, "z": 0.0}] * 21,
            "mode": mode,
        },
    )
    assert response.status_code == 200
    assert "label" in response.json
    assert "confidence" in response.json


def test_status_includes_model_metadata(client):
    response = client.get("/api/status")
    assert response.status_code == 200
    assert "mode" in response.json
    assert isinstance(response.json["words"], list)
