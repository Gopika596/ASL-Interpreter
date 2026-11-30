"""Tests for GET /api/dataset_status — MS-ASL pipeline progress.

Verifies that the endpoint responds successfully, returns JSON, and includes
all expected fields.  No filesystem data is modified to make tests pass.
"""
from app.core.config import CLIPS_DIR, RAW_SEQ_DIR


EXPECTED_FIELDS = ("planned", "downloaded", "words", "sequences")


def test_dataset_status_responds_ok(client):
    """The endpoint returns HTTP 200."""
    resp = client.get("/api/dataset_status")
    assert resp.status_code == 200


def test_dataset_status_returns_json(client):
    """The response body is valid JSON."""
    resp = client.get("/api/dataset_status")
    data = resp.get_json()
    assert data is not None


def test_dataset_status_has_expected_fields(client):
    """All four expected fields are present in the response."""
    resp = client.get("/api/dataset_status")
    data = resp.get_json()
    for field in EXPECTED_FIELDS:
        assert field in data, f"missing field: {field}"


def test_dataset_status_field_types(client):
    """Each field is an integer (counts of clips/sequences)."""
    resp = client.get("/api/dataset_status")
    data = resp.get_json()
    for field in EXPECTED_FIELDS:
        assert isinstance(data[field], int), (
            f"{field} should be int, got {type(data[field]).__name__}"
        )
