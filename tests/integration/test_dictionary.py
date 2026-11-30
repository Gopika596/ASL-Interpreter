"""Tests for GET /api/dictionary — the sign dictionary endpoint.

Covers:
  * No ``q`` query parameter (returns the full dictionary).
  * A valid search query (returns matching signs only).
  * A query that matches nothing (returns an empty list, count 0).

The tests verify response structure and count consistency without
modifying any data on the filesystem.
"""


def test_dictionary_no_query(client):
    """Without ``q`` the full dictionary is returned."""
    resp = client.get("/api/dictionary")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "signs" in data
    assert isinstance(data["signs"], list)
    assert len(data["signs"]) > 0
    # count must match the actual list length
    assert data["count"] == len(data["signs"])


def test_dictionary_valid_search(client):
    """A valid query returns only matching signs."""
    resp = client.get("/api/dictionary?q=book")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "signs" in data
    assert isinstance(data["signs"], list)
    # count must match the actual list length
    assert data["count"] == len(data["signs"])
    # every returned sign must actually match the query
    for sign in data["signs"]:
        q = "book"
        assert (
            q in sign["label"].lower()
            or q in sign["how"].lower()
            or q in sign["category"].lower()
        )
    # "BOOK" is in the canonical dictionary
    assert any(s["label"] == "BOOK" for s in data["signs"])


def test_dictionary_no_matches(client):
    """A query that matches nothing returns an empty list and count 0."""
    resp = client.get("/api/dictionary?q=zzzznotreal")
    assert resp.status_code == 200
    data = resp.get_json()
    assert "signs" in data
    assert isinstance(data["signs"], list)
    assert len(data["signs"]) == 0
    assert data["count"] == 0


def test_dictionary_count_consistency_no_query(client):
    """The ``count`` field always equals ``len(signs)`` for the full listing."""
    resp = client.get("/api/dictionary")
    data = resp.get_json()
    assert data["count"] == len(data["signs"])


def test_dictionary_count_consistency_with_query(client):
    """The ``count`` field always equals ``len(signs)`` for a filtered query."""
    resp = client.get("/api/dictionary?q=a")
    data = resp.get_json()
    assert data["count"] == len(data["signs"])


def test_presentation_scope(client):
    signs=client.get('/api/dictionary').get_json()['signs']
    labels={s['label'] for s in signs}
    assert labels==set('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')|{'BIG','BLACK','BOOK','BORED'}
    assert all(s['category']!='Two-hand signs' for s in signs)
    assert client.get('/api/dictionary?q=again').get_json()['signs']==[]
