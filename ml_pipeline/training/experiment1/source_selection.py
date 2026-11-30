#!/usr/bin/env python
"""Explicit, auditable train-source selection for the 100-class pipeline.

Why this module exists
----------------------
`ml_pipeline/training/c99/train.py::load_split` walks the split directory with
`rglob("*.npy")` and groups by the parent directory name. On the exp_100 layout
that silently returns official *and* auxiliary sequences, so `Config.use_aux`
had no effect on what was fitted. A configuration labelled `official-only` was
in fact trained on 896 sequences (705 official + 191 auxiliary). This module
makes source inclusion a property of the resolved file list, so the label on a
configuration is a fact about the run instead of an intention.

Layout contract
---------------
A dataset is expected to use `<split>/<source>/<gloss>/<file>.npy`, for example

    train/official/<GLOSS>/*.npy      official MS-ASL train sequences
    train/auxiliary/<GLOSS>/aux_*.npy confirmed auxiliary train sequences
    val/official/<GLOSS>/*.npy        official MS-ASL val sequences
    test/official/<GLOSS>/*.npy       official MS-ASL test sequences

A two-level layout `<split>/<gloss>/*.npy` carries no source label and is
REJECTED unless the caller states the source out loud via `flat_source`. That
is deliberate: the previous failure mode was an unlabelled file being counted
as whatever the run claimed.

Safety rules enforced here
--------------------------
* Only the declared sources for the declared mode are eligible. `official-only`
  resolves zero auxiliary paths, by construction.
* Training arrays can only be built from the `train` split, so validation and
  test sequences cannot reach the fit.
* Auxiliary data is train-only: resolving it from `val` or `test` is an error.
* Files are read-only. Nothing here creates, moves, links or deletes anything.
* The label space is the manifest's full declared vocabulary, even when a
  source policy leaves a label with zero training examples, so the output layer
  keeps all 100 label indices. The coverage shortfall is reported, not hidden.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ml.preprocessing import normalize_sequence, pad_sequence

MAX_LEN = 30
MIN_FRAMES = 5
TRAIN_SOURCES = ("official", "auxiliary")

SOURCE_MODES = {
    "official-only": ("official",),
    "official+auxiliary": ("official", "auxiliary"),
}

SPLITS = ("train", "val", "test")


class SourceSelectionError(RuntimeError):
    """Raised when the requested selection cannot be honoured exactly."""


_AUDIT_LOG = []


def reset_audit():
    """Start a fresh record of which splits this process has read."""
    _AUDIT_LOG.clear()


def audit_log():
    """Every (split, mode, files_selected) resolved so far, in order.

    A run that claims to have read only train and val produces exactly those
    entries, which is checkable evidence rather than a promise.
    """
    return [dict(e) for e in _AUDIT_LOG]


@dataclass(frozen=True)
class Sample:
    gloss: str
    source: str
    relative_path: str


@dataclass(frozen=True)
class SplitSelection:
    split: str
    mode: str
    allowed_sources: tuple
    files_found: int
    files_rejected_short: int
    samples: tuple


def resolve_split_files(data_dir, split, mode, flat_source=None):
    """Resolve the exact file list for `split` under the named source `mode`.

    Returns a SplitSelection whose `samples` are the individual accepted files.
    Selection is filesystem-level and happens before any array is loaded, so a
    run can record precisely which files it fitted.
    """
    if split not in SPLITS:
        raise SourceSelectionError(
            f"unknown split {split!r}; expected one of {SPLITS}")
    if split != "train" and mode != "official-only":
        raise SourceSelectionError(
            f"split {split!r} may only be read with mode 'official-only'; "
            "auxiliary data is train-only by construction")
    if mode not in SOURCE_MODES:
        raise SourceSelectionError(
            f"unknown source mode {mode!r}; expected one of "
            f"{sorted(SOURCE_MODES)}")

    allowed = SOURCE_MODES[mode]
    split_dir = Path(data_dir) / split
    if not split_dir.is_dir():
        raise SourceSelectionError(f"split directory not found: {split_dir}")

    found, samples = 0, []
    for npy in sorted(split_dir.rglob("*.npy")):
        parts = npy.relative_to(split_dir).parts
        if len(parts) >= 3:
            source, gloss = parts[-3], parts[-2]
        elif len(parts) == 2 and flat_source:
            source, gloss = flat_source, parts[-2]
        else:
            raise SourceSelectionError(
                f"{npy} does not carry a source label. A two-level layout "
                f"<split>/<gloss>/<file>.npy cannot be attributed to a source; "
                "pass flat_source=... to declare it explicitly, otherwise "
                "refuse rather than guess")
        if source not in TRAIN_SOURCES:
            raise SourceSelectionError(
                f"{npy} declares unknown source {source!r}; expected one of "
                f"{TRAIN_SOURCES}")
        found += 1
        if source not in allowed:
            continue
        samples.append(Sample(gloss=gloss, source=source,
                              relative_path=npy.relative_to(data_dir).as_posix()))

    _AUDIT_LOG.append({
        "split": split,
        "source_mode": mode,
        "npy_files_in_split": found,
        "files_selected": len(samples),
        "files_by_source_seen": dict(sorted(Counter(
            s.source for s in samples).items())),
        "files_excluded_by_source": found - len(samples),
    })

    return SplitSelection(
        split=split, mode=mode, allowed_sources=allowed, files_found=found,
        files_rejected_short=0, samples=tuple(samples))


def _arrays_from_selection(selection, data_dir, labels):
    """Materialise the resolved samples as (X, y, kept, rejected_short)."""
    l2i = {g: i for i, g in enumerate(labels)}
    X, y, kept = [], [], []
    rejected_short = []
    for s in selection.samples:
        if s.gloss not in l2i:
            raise SourceSelectionError(
                f"{s.relative_path} has gloss {s.gloss!r} which is not in the "
                "declared label space")
        npy = Path(data_dir) / s.relative_path
        seq = np.load(npy)
        if seq.shape[0] < MIN_FRAMES:
            rejected_short.append(s.relative_path)
            continue
        X.append(pad_sequence(normalize_sequence(seq), max_len=MAX_LEN))
        y.append(l2i[s.gloss])
        kept.append(s)
    if not X:
        raise SourceSelectionError(
            f"selection {selection.split}/{selection.mode} resolved zero "
            "usable samples")
    return (np.stack(X).astype(np.float32), np.array(y, np.int64),
            tuple(kept), tuple(rejected_short))


def _summarise(selection, kept, labels):
    by_source, by_class = {}, {}
    for s in kept:
        by_source[s.source] = by_source.get(s.source, 0) + 1
        by_class[s.gloss] = by_class.get(s.gloss, 0) + 1
    counts = sorted(by_class.values())
    return {
        "split": selection.split,
        "source_mode": selection.mode,
        "allowed_sources": list(selection.allowed_sources),
        "npy_files_in_split": selection.files_found,
        "npy_files_selected_by_source_filter": len(selection.samples),
        "npy_files_excluded_by_source_filter": (
            selection.files_found - len(selection.samples)),
        "samples_loaded": len(kept),
        "files_rejected_too_short": selection.files_rejected_short,
        "by_source": dict(sorted(by_source.items())),
        "classes_with_at_least_one_sample": len(by_class),
        "classes_with_zero_samples": sorted(set(labels) - set(by_class)),
        "per_class_counts": dict(sorted(by_class.items())),
        "min_per_class": counts[0] if counts else 0,
        "median_per_class": counts[len(counts) // 2] if counts else 0,
        "max_per_class": counts[-1] if counts else 0,
        "classes_below_train_floor_10": sorted(
            g for g, c in by_class.items() if c < 10),
    }


def load_split(data_dir, split, mode, labels, flat_source=None):
    """Load one split under an explicit source mode.

    `labels` fixes the output-layer width. It is the manifest's declared
    vocabulary, so a label with no samples in this policy still keeps its index.
    """
    selection = resolve_split_files(data_dir, split, mode, flat_source=flat_source)
    X, y, kept, rejected = _arrays_from_selection(selection, data_dir, labels)
    selection = SplitSelection(
        split=selection.split, mode=selection.mode,
        allowed_sources=selection.allowed_sources,
        files_found=selection.files_found,
        files_rejected_short=len(rejected), samples=selection.samples)
    return X, y, kept, _summarise(selection, kept, labels)


def load_training_arrays(data_dir, mode, labels, manifest=None,
                         flat_source=None):
    """Load the train split only, under an explicit source mode.

    Validation and test data are unreachable from this function by
    construction: it accepts no split argument and passes 'train' internally.

    `manifest` is optional. When supplied, the declared class list is checked
    against the requested label space before anything is loaded, so a dataset
    whose manifest disagrees with the caller's vocabulary fails immediately
    rather than after the arrays are built.
    """
    if mode not in SOURCE_MODES:
        raise SourceSelectionError(f"unknown source mode {mode!r}")
    if manifest is not None:
        declared = list(manifest.get("classes", labels))
        if declared != list(labels):
            raise SourceSelectionError(
                "label space does not match the dataset manifest: "
                f"{len(labels)} requested vs {len(declared)} declared")
    return load_split(data_dir, "train", mode, labels, flat_source=flat_source)


def load_evaluation_arrays(data_dir, split, labels, flat_source=None):
    """Load val or test. Auxiliary data is refused; these splits are official."""
    if split not in ("val", "test"):
        raise SourceSelectionError(
            f"evaluation loads accept 'val' or 'test', not {split!r}")
    return load_split(data_dir, split, "official-only", labels,
                      flat_source=flat_source)


def cross_check_against_manifest(data_dir, manifest, mode, labels,
                                 kept, summary):
    """Reconcile the resolved selection with the dataset manifest.

    Confirms that per-source totals add up to the manifest's train total, that
    auxiliary files exist only under train/, and that every selected gloss is a
    declared class. Returns a dict of checks rather than raising, so the report
    can show the arithmetic.
    """
    root = Path(data_dir)
    on_disk = {
        "official": len(list((root / "train" / "official").rglob("*.npy"))),
        "auxiliary": len(list((root / "train" / "auxiliary").rglob("*.npy"))),
    }
    aux_outside_train = sum(
        len(list((root / s / "auxiliary").rglob("*.npy")))
        for s in ("val", "test") if (root / s / "auxiliary").is_dir())
    man_train = manifest.get("split_counts", {}).get("train")
    man_aux = manifest.get("auxiliary_count")
    expected = {"official-only": on_disk["official"],
                "official+auxiliary": on_disk["official"] + on_disk["auxiliary"]}
    checks = {
        "mode": mode,
        "selected_by_source_on_disk": {k: summary["by_source"].get(k, 0)
                                       for k in TRAIN_SOURCES},
        "selected_total": summary["samples_loaded"],
        "expected_total_for_mode": expected[mode],
        "selected_matches_expected": summary["samples_loaded"] == expected[mode],
        "manifest_train_total": man_train,
        "manifest_auxiliary_count": man_aux,
        "on_disk_auxiliary_count": on_disk["auxiliary"],
        "auxiliary_matches_manifest": (man_aux is None
                                       or man_aux == on_disk["auxiliary"]),
        "official_plus_auxiliary_matches_manifest_train_total": (
            man_train is None
            or on_disk["official"] + on_disk["auxiliary"] == man_train),
        "auxiliary_files_outside_train": aux_outside_train,
        "auxiliary_confined_to_train": aux_outside_train == 0,
        "glosses_all_declared": set(s.gloss for s in kept) <= set(labels),
        "selected_files_sample": [s.relative_path for s in kept[:5]],
    }
    failures = [k for k, v in checks.items()
                if isinstance(v, bool) and not v]
    checks["failures"] = failures
    checks["pass"] = not failures
    return checks


def source_manifest(data_dir, labels, summaries, checks):
    """The reproducibility record written next to the model."""
    return {
        "dataset": Path(data_dir).as_posix(),
        "num_classes": len(labels),
        "label_space": "manifest declared vocabulary; a label with no selected "
                       "sample keeps its output index and is reported as "
                       "untrainable rather than removed",
        "min_frames_to_keep": MIN_FRAMES,
        "max_frames": MAX_LEN,
        "splits": summaries,
        "cross_check": checks,
        "dataset_files_modified": False,
        "note": ("file lists resolved on disk before loading; no dataset file "
                 "was created, moved, relinked or deleted by this run"),
    }


def read_manifest(data_dir):
    return json.loads((Path(data_dir) / "manifest.json").read_text(
        encoding="utf-8"))