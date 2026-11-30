"""Experiment 4 matched file selection.

The three arms must see byte-identical training and validation file lists, or a
difference in their scores is not attributable to the feature block. This module
resolves that list **once**, on disk, before a single array is loaded, and hands
the same tuple to every arm.

Selection is layered on top of the experiment-1 source policy rather than
replacing it, so the audited ``official-only`` guarantee is preserved:

    experiment1.source_selection.resolve_split_files   <- which files are eligible
    experiment4.matched_selection                     <- which of those are usable

The only addition is the exclusion of pre-normalized files.

Why those files are excluded
----------------------------
The processed dataset is not internally consistent. Most files are raw
``(30, 21, 3)`` MediaPipe landmarks, and a minority are stored already
normalized as ``(30, 63)``:

    train/official   681 raw  +  24 pre-normalized  (all ``nurse_*``, class NURSE)
    val/official     225 raw  +   1 pre-normalized  (``val_000271_c063.npy``)
    test/official    365 raw  +   0
    train/auxiliary    0 raw  + 191 pre-normalized

A ``(30, 63)`` file has already had the wrist subtracted, so its absolute wrist
position and its true palm scale are unrecoverable. There are exactly three ways
to handle it in a trajectory experiment and only one of them is honest:

* zero-fill the block — rejected. It hands the model a perfect
  "trajectory block is all zeros therefore this is NURSE" shortcut, and NURSE is
  inside the evaluation scope, so the treatment would be scored on a signature
  the control invented.
* impute from the clip — rejected. There is nothing to impute from.
* **exclude from every arm** — adopted. The same 25 files leave all three arms
  together, so the arms stay matched, and NURSE falls into the label space's
  existing zero-training-example policy (``class_weights`` already assigns 0.0 to
  a label with no training sample). **NURSE keeps its output index. No label is
  removed from the 100-class vocabulary.**

The test split is unreachable from every entry point here. ``load_matched_arrays``
is train-only by construction and ``load_matched_evaluation_arrays`` accepts
``"val"`` only; ``"test"`` raises.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.ml.preprocessing import normalize_sequence, pad_sequence
from ml_pipeline.training.experiment1 import source_selection as ss
from ml_pipeline.training.experiment4 import trajectory_features as tf

MAX_LEN = ss.MAX_LEN
MIN_FRAMES = ss.MIN_FRAMES
EVAL_SPLITS = ("val",)
FORBIDDEN_SPLITS = ("test",)


class MatchedSelectionError(RuntimeError):
    """Raised when a requested matched selection cannot be honoured exactly."""


@dataclass(frozen=True)
class MatchedSample:
    gloss: str
    source: str
    relative_path: str
    array_shape: tuple


@dataclass(frozen=True)
class MatchedSelection:
    split: str
    mode: str
    samples: tuple            # raw (T, 21, 3) files only
    excluded_prenormalized: tuple
    candidate_count: int      # files the source policy made eligible

    @property
    def paths(self) -> tuple:
        return tuple(s.relative_path for s in self.samples)

    @property
    def excluded_paths(self) -> tuple:
        return tuple(s.relative_path for s in self.excluded_prenormalized)


def classify_file(path: Path) -> tuple:
    """Return the stored array shape of *path* without reading its contents."""
    arr = np.load(path, mmap_mode="r")
    try:
        return tuple(int(v) for v in arr.shape)
    finally:
        del arr


def resolve_matched_files(data_dir, split: str, mode: str = "official-only",
                          flat_source: str | None = None) -> MatchedSelection:
    """Resolve the exact file list all experiment-4 arms will share.

    Delegates the source policy to experiment 1, then drops the pre-normalized
    files. Nothing is loaded except each array's shape.
    """
    if split in FORBIDDEN_SPLITS:
        raise MatchedSelectionError(
            f"split {split!r} is not reachable from experiment 4: the wrist-"
            "trajectory hypothesis is selected on validation, and test must stay "
            "closed until a gate decides otherwise")
    base = ss.resolve_split_files(data_dir, split, mode, flat_source=flat_source)

    samples, excluded = [], []
    root = Path(data_dir)
    for s in base.samples:
        shape = classify_file(root / s.relative_path)
        record = MatchedSample(gloss=s.gloss, source=s.source,
                               relative_path=s.relative_path, array_shape=shape)
        if len(shape) == 2 and shape[-1] == tf.BASE_DIM:
            excluded.append(record)
        else:
            if len(shape) == 3 and shape[1:] != (21, 3):
                raise MatchedSelectionError(
                    f"{s.relative_path} has unexpected raw shape {shape}; "
                    "expected (T, 21, 3)")
            if shape[0] < MIN_FRAMES:
                raise MatchedSelectionError(
                    f"{s.relative_path} has {shape[0]} frames, below the "
                    f"experiment minimum of {MIN_FRAMES}")
            samples.append(record)

    if not samples:
        raise MatchedSelectionError(
            f"selection {split}/{mode} resolved zero usable raw-landmark files")

    return MatchedSelection(split=split, mode=mode, samples=tuple(samples),
                            excluded_prenormalized=tuple(excluded),
                            candidate_count=len(base.samples))


def build_arm_arrays(data_dir, selection: MatchedSelection, labels,
                     arm: str, calibration: dict | None = None):
    """Materialise one arm's arrays from *selection*.

    Every arm calls this with the same ``selection`` object, so the file list is
    identical by construction rather than by re-derivation. The 63 base features
    are byte-identical across arms: they come from the same
    ``normalize_sequence`` call, and the block is concatenated after it.
    """
    if arm not in tf.ARMS:
        raise MatchedSelectionError(f"unknown arm {arm!r}; expected {tf.ARMS}")
    l2i = {g: i for i, g in enumerate(labels)}
    root = Path(data_dir)
    width = tf.ARM_FEATURE_DIM[arm]
    X = np.zeros((len(selection.samples), MAX_LEN, width), dtype=np.float32)
    y = np.zeros(len(selection.samples), dtype=np.int64)
    kept, blocks = [], []

    for row, s in enumerate(selection.samples):
        if s.gloss not in l2i:
            raise MatchedSelectionError(
                f"{s.relative_path} has gloss {s.gloss!r}, which is not in the "
                "declared label space")
        seq = np.load(root / s.relative_path)
        base = pad_sequence(normalize_sequence(seq), max_len=MAX_LEN)
        if arm == "A0":
            X[row] = base
        else:
            block = build_block(seq, arm, calibration)
            X[row, :, :tf.BASE_DIM] = base
            X[row, :, tf.BASE_DIM:] = block
        blocks.append(tf.wrist_trajectory_block(seq))
        y[row] = l2i[s.gloss]
        kept.append(s)

    return X, y, tuple(kept), np.asarray(blocks, dtype=np.float32)


def build_block(seq: np.ndarray, arm: str, calibration: dict | None) -> np.ndarray:
    """Return the ``(T, BLOCK_DIM)`` broadcast block for *arm*."""
    arr = np.asarray(seq)
    if arm == "A1":
        block = tf.wrist_trajectory_block(seq)
    elif arm == "A2":
        if calibration is None:
            raise MatchedSelectionError("arm A2 requires a placebo calibration")
        block = tf.placebo_block(seq, calibration)
    else:
        raise MatchedSelectionError(f"arm {arm!r} has no feature block")
    return np.repeat(block[None, :], arr.shape[0], axis=0)


def load_matched_training(data_dir, labels, mode: str = "official-only",
                          flat_source: str | None = None):
    """Train-only entry point. Takes no split argument."""
    if mode not in ss.SOURCE_MODES:
        raise MatchedSelectionError(f"unknown source mode {mode!r}")
    selection = resolve_matched_files(data_dir, "train", mode, flat_source)
    return selection


def load_matched_validation(data_dir, labels, mode: str = "official-only",
                            flat_source: str | None = None):
    """Validation-only entry point. Refuses ``train`` and ``test``."""
    if mode not in ss.SOURCE_MODES:
        raise MatchedSelectionError(f"unknown source mode {mode!r}")
    selection = resolve_matched_files(data_dir, "val", mode, flat_source)
    return selection


def summarise(selection: MatchedSelection, labels) -> dict:
    """The auditable record of what was selected and what was dropped."""
    counts = {}
    for s in selection.samples:
        counts[s.gloss] = counts.get(s.gloss, 0) + 1
    excluded_classes = sorted({s.gloss for s in selection.excluded_prenormalized})
    values = sorted(counts.values())
    return {
        "split": selection.split,
        "source_mode": selection.mode,
        "candidate_files_from_source_policy": selection.candidate_count,
        "raw_landmark_files_kept": len(selection.samples),
        "prenormalized_files_excluded": len(selection.excluded_prenormalized),
        "prenormalized_excluded_paths": list(selection.excluded_paths),
        "classes_losing_every_sample_to_the_exclusion": excluded_classes,
        "classes_with_at_least_one_sample": len(counts),
        "classes_with_zero_samples": sorted(set(labels) - set(counts)),
        "per_class_counts": dict(sorted(counts.items())),
        "min_per_class": values[0] if values else 0,
        "median_per_class": values[len(values) // 2] if values else 0,
        "max_per_class": values[-1] if values else 0,
        "classes_below_train_floor_10": sorted(
            g for g, c in counts.items() if c < 10),
        "selected_files": [s.relative_path for s in selection.samples],
    }


def trainable_scope(per_class_counts: dict, val_per_class_counts: dict) -> list:
    """Classes that have at least one train sample and at least one val sample.

    This is the predeclared selection and reporting scope. It is identical for
    all three arms because they share one file list, and it excludes any label
    that the pre-normalized exclusion has left untrained, so the reported macro
    average never scores a label the model could not have learned.
    """
    return sorted(g for g, n in per_class_counts.items()
                  if n >= 1 and val_per_class_counts.get(g, 0) >= 1)


def measurable_scope(val_per_class_counts: dict, labels) -> list:
    """Every label with at least one validation example, as experiment 1 used."""
    return sorted(g for g in labels if val_per_class_counts.get(g, 0) >= 1)
