"""Database layer: SQLite-backed sign dictionary.

On first start the dictionary table is created and seeded from the
canonical in-code sign list.  Uses stdlib ``sqlite3`` — no extra
dependencies required.
"""
from __future__ import annotations

import os
import sqlite3

from app.core.config import DATA_DIR, DB_PATH
from app.core.logging import get_logger
from app.models.schemas import DICTIONARY

logger = get_logger(__name__)


def init_db(db_path: str | None = None) -> str:
    """Create and seed the sign dictionary database.

    Returns the path to the database file.
    """
    path = db_path or DB_PATH
    os.makedirs(os.path.dirname(path) or DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS signs("
        "label TEXT PRIMARY KEY, category TEXT NOT NULL, howto TEXT NOT NULL)"
    )
    count = conn.execute("SELECT COUNT(*) FROM signs").fetchone()[0]
    if count == 0:
        conn.executemany(
            "INSERT INTO signs(label, category, howto) VALUES(?, ?, ?)",
            [(s["label"], s["category"], s["how"]) for s in DICTIONARY],
        )
        logger.info("Seeded sign dictionary: %d signs", len(DICTIONARY))
    else:
        logger.info("Sign dictionary already has %d entries", count)
    conn.commit()
    conn.close()
    return path


def get_connection(db_path: str | None = None):
    """Return a ``sqlite3.Connection`` with Row factory enabled."""
    conn = sqlite3.connect(db_path or DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def search_signs(query: str = "") -> list[dict]:
    """Return all signs, optionally filtered by a case-insensitive *query*."""
    q = (query or "").strip().lower()
    conn = get_connection()
    try:
        if q:
            rows = conn.execute(
                "SELECT label, category, howto FROM signs "
                "WHERE label LIKE ? OR howto LIKE ? OR category LIKE ? "
                "ORDER BY category, label",
                (f"%{q}%", f"%{q}%", f"%{q}%"),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT label, category, howto FROM signs "
                "ORDER BY category, label"
            ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]
