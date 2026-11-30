"""Model route blueprint — status, dictionary, and dataset endpoints.

* ``GET  /api/status``        — recognition mode, thresholds, word vocab
* ``GET  /api/dictionary``    — all signs (optionally ``?q=search``)
* ``GET  /api/dataset_status`` — MS-ASL pipeline progress
"""
from __future__ import annotations

import glob
import os

from app.utils.presentation import PRESENTATION_WORDS, visible_sign

from flask import Blueprint, current_app, has_app_context, jsonify, request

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
    WORD_MODEL_VERSION,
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

    active_word_model = None
    active_word_labels = None
    if has_app_context():
        active_word_model = current_app.config.get("WORD_MODEL")
        active_word_labels = current_app.config.get("WORD_LABELS")

    if active_word_model is not None:
        active_word_model_loaded = True
        words = list(active_word_labels or [])
        word_mode = "MODEL"
        active_word_labels_count = len(words)
        svc = TranslationService()
        static_model = current_app.config.get("STATIC_MODEL") if has_app_context() else None
        svc._model = static_model
        mode = svc.model_mode
    else:
        svc = TranslationService()
        mode = svc.model_mode
        words = list(svc.supported_words)
        word_mode = svc.word_mode
        active_word_model_loaded = False
        active_word_labels_count = len(words)

    return jsonify(
        mode=mode,
        labels=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + RULE_NUMBERS,
        letter_labels=list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
        number_labels=RULE_NUMBERS,
        word_mode=word_mode,
        words=[w for w in words if w in PRESENTATION_WORDS],
        seq_len=SEQ_LEN,
        word_conf_threshold=WORD_CONF_THRESHOLD,
        word_smooth_window=WORD_SMOOTH_WINDOW,
        word_commit_votes=WORD_COMMIT_VOTES,
        word_cooldown_frames=WORD_COOLDOWN_FRAMES,
        conf_threshold=CONF_THRESHOLD,
        smooth_window=SMOOTH_WINDOW,
        commit_votes=COMMIT_VOTES,
        cooldown_frames=COOLDOWN_FRAMES,
        active_word_model_version=WORD_MODEL_VERSION,
        active_word_model_loaded=active_word_model_loaded,
        active_word_model_labels_count=active_word_labels_count,
    )


@model_bp.get("/dictionary")
def dictionary():
    """Every supported sign, optionally filtered by ``?q=search text``."""
    q = (request.args.get("q") or "").strip()
    if q:
        # Filter in memory if DB not yet initialised
        filtered = []
        for s in _fallback_dictionary():
            # support both schemas
            how = s.get("how") or s.get("howto") or ""
            if (
                q.lower() in s.get("label", "").lower()
                or q.lower() in how.lower()
                or q.lower() in s.get("category", "").lower()
            ):
                filtered.append(s)
        return jsonify(count=len(filtered), signs=filtered)

    try:
        signs = search_signs(q)
        # Normalize to include 'how' for frontend compatibility
        normalized = []
        for s in signs:
            # Existing databases may still contain removed dictionary entries.
            if not visible_sign(s.get("label")):
                continue
            normalized.append({
                "label": s.get("label"),
                "category": s.get("category"),
                "how": s.get("howto") or s.get("how") or "",
            })
        signs = normalized
    except Exception:
        signs = []
        for s in _fallback_dictionary():
            signs.append({
                "label": s.get("label"),
                "category": s.get("category"),
                "how": s.get("how") or s.get("howto") or "",
            })
    return jsonify(count=len(signs), signs=signs)


def _fallback_dictionary():
    """Return sign dict from code if the DB query fails."""
    from app.models.schemas import DICTIONARY
    return [dict(s) for s in DICTIONARY if visible_sign(s.get("label"))]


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
