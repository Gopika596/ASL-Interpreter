"""Model route blueprint — status, dictionary, and dataset endpoints.

* ``GET  /api/status``        — recognition mode, thresholds, word vocab
* ``GET  /api/dictionary``    — all signs (optionally ``?q=search``)
* ``GET  /api/dataset_status`` — MS-ASL pipeline progress
"""
from __future__ import annotations

import glob
import os

from flask import Blueprint, jsonify, request

from app.core.config import (
    COMMIT_VOTES,
    COOLDOWN_FRAMES,
    CONF_THRESHOLD,
    CLIPS_DIR,
    DATA_DIR,
    RAW_SEQ_DIR,
    SEQ_LEN,
    SMOOTH_WINDOW,
    WORD_COMMIT_VOTES,
    WORD_CONF_THRESHOLD,
    WORD_COOLDOWN_FRAMES,
    WORD_SMOOTH_WINDOW,
)
from app.core.logging import get_logger
from app.models.database import init_db, search_signs

model_bp = Blueprint("model", __name__, url_prefix="/api")
logger = get_logger(__name__)

# Rule-engine supported labels
RULE_LETTERS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W",
    "X", "Y",
]
RULE_NUMBERS = [str(d) for d in range(10)]
RULE_EXTRA = ["THUMBS UP", "I LOVE YOU"]


@model_bp.get("/status")
def status():
    """Runtime configuration + model availability."""
    from app.services.translation_service import TranslationService

    svc = TranslationService()
    return jsonify(
        mode=svc.model_mode,
        labels=RULE_LETTERS + RULE_NUMBERS + RULE_EXTRA,
        letter_labels=RULE_LETTERS,
        number_labels=RULE_NUMBERS,
        word_mode=svc.word_mode,
        words=svc.supported_words,
        seq_len=SEQ_LEN,
        word_conf_threshold=WORD_CONF_THRESHOLD,
        word_smooth_window=WORD_SMOOTH_WINDOW,
        word_commit_votes=WORD_COMMIT_VOTES,
        word_cooldown_frames=WORD_COOLDOWN_FRAMES,
        conf_threshold=CONF_THRESHOLD,
        smooth_window=SMOOTH_WINDOW,
        commit_votes=COMMIT_VOTES,
        cooldown_frames=COOLDOWN_FRAMES,
    )


@model_bp.get("/dictionary")
def dictionary():
    """Every supported sign, optionally filtered by ``?q=search text``."""
    q = (request.args.get("q") or "").strip()
    if q:
        # Filter in memory if DB not yet initialised
        filtered = [
            s for s in _fallback_dictionary()
            if q.lower() in s["label"].lower()
            or q.lower() in s["how"].lower()
            or q.lower() in s["category"].lower()
        ]
        return jsonify(count=len(filtered), signs=filtered)

    try:
        signs = search_signs(q)
    except Exception:
        signs = _fallback_dictionary()
    return jsonify(count=len(signs), signs=signs)


def _fallback_dictionary():
    """Return sign dict from code if the DB query fails."""
    from app.models.schemas import DICTIONARY
    return [dict(s) for s in DICTIONARY]


@model_bp.get("/dataset_status")
def dataset_status():
    """Live MS-ASL pipeline progress for the dashboard."""
    clips_dir = CLIPS_DIR
    plan_path = os.path.join(clips_dir, "plan.json")

    planned = 0
    if os.path.exists(plan_path):
        import json

        try:
            with open(plan_path) as f:
                planned = len(json.load(f))
        except Exception:
            pass

    downloaded = len(glob.glob(os.path.join(clips_dir, "*.mp4")))

    words = 0
    seqs = 0
    if os.path.isdir(RAW_SEQ_DIR):
        import numpy as np

        for fp in glob.glob(os.path.join(RAW_SEQ_DIR, "*.npy")):
            try:
                seqs += int(len(np.load(fp)))
                words += 1
            except Exception:
                pass

    return jsonify(
        planned=planned,
        downloaded=downloaded,
        words=words,
        sequences=seqs,
    )
