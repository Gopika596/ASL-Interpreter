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


def test_status_reports_active_word_model_metadata(client, monkeypatch):
    from app.core.config import WORD_MODEL_VERSION

    def fake_load_word_model(self):
        self._word_model = None
        self._word_labels = None

    monkeypatch.setattr(
        "app.services.translation_service.TranslationService._ensure_word_model",
        fake_load_word_model,
    )

    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json
    assert data["active_word_model_version"] == WORD_MODEL_VERSION
    assert data["active_word_model_loaded"] is False
    assert data["active_word_model_labels_count"] == 0

    with client.application.app_context():
        client.application.config["WORD_MODEL"] = object()
        client.application.config["WORD_LABELS"] = ["HELLO", "WORLD"]

    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json
    assert data["active_word_model_version"] == WORD_MODEL_VERSION
    assert data["active_word_model_loaded"] is True
    assert data["active_word_model_labels_count"] == 2
    assert data["words"] == ["HELLO", "WORLD"]
