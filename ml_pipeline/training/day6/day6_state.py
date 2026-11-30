"""Shared Day 6 paths and the usable-candidate view.

Keeps the acquisition runner and the reporting modules pointed at the same
locations, and exposes the "usable candidate" list (the inventory's candidate
records with their provenance attached) so acquisition and reporting cannot
disagree about what is in scope.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day6"
NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6"
SHEETS = PROJECT_ROOT / "_day6_frames" / "new"

PROGRESS = OUT_DIR / "acquisition_progress.json"
SUMMARY = OUT_DIR / "acquisition_summary.json"
INVENTORY = OUT_DIR / "candidate_inventory_day6.json"
USABLE = OUT_DIR / "candidate_inventory_usable.json"

# Every tree whose sequences must be checked for duplicates.
EXISTING_NPY_DIRS = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5",
    NPY_DIR,
]
# Whole videos already downloaded on earlier days, reusable for frame cuts.
LOCAL_POOLS = [
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot",
    PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5",
    RAW_DIR,
]


def LOAD(name: str, default=None):
    p = OUT_DIR / name
    if not p.is_file():
        return default if default is not None else []
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default if default is not None else []


def write_usable_candidates() -> int:
    """Flatten the per-class inventory into the candidate records to attempt."""
    inv = json.loads(INVENTORY.read_text(encoding="utf-8"))
    norm = json.loads((OUT_DIR / "wlasl_normalized.json").read_text(encoding="utf-8"))
    dead_hosts = {"aslsignbank", "handspeak", "signingsavvy", "aslpro"}
    wanted = {c["gloss"] for c in inv["classes"]}
    out = []
    for r in norm:
        g = r["gloss_upper"]
        if g not in wanted or r["source"] in dead_hosts or r["non_http"]:
            continue
        out.append(r)
    USABLE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return len(out)


PRIORITY = []   # populated by build_priority6
CANDIDATES = []  # populated by build_priority6
