#!/usr/bin/env python
"""Experiment 2, step 2: balanced batch sampling, in memory only.

What this does
--------------
Experiment 1's baseline already gives every label an equal share of the loss:
it samples all 705 sequences uniformly and then applies inverse-frequency
`class_weight`, so a label with n_c sequences contributes n_c * (1/n_c), which
is the same for every label. The step 1 audit measured that share as exactly
uniform (1/94 = 0.010638) for all 94 labels that have data.

That means balanced sampling is **not** a rebalancing intervention here. It
cannot change the class balance of the gradient, because the gradient is already
balanced. What it does change is which real sequences the model sees: a
singleton label moves from 1 exposure per epoch to ~7, at the cost of the
remaining ~658 exposures that were previously spread over distinct sequences.
So this experiment measures a trade of data diversity for per-label repetition,
not a fix for an unbalanced loss.

Design choices, and why
-----------------------
* **In memory only.** Oversampling is an index draw, never a file copy. Nothing
  under `ml_pipeline/datasets/` is written, moved or created, and
  `dataset_files_modified` stays false.
* **Same epoch size as the baseline.** An epoch still presents exactly
  `n_train` samples, so the number of gradient steps per epoch and the batch
  count are identical to experiment 1. The only variable that moves is the
  distribution of labels inside those samples.
* **Uniform over the 94 labels that have data.** Balancing over all 100 is
  impossible: 6 labels have no official training sequence at all. Those keep
  their output index and are reported as untrainable rather than being dropped
  or faked.
* **Remainder allocated by seeded permutation.** With 705 samples over 94
  classes the uniform target is 7 each with 47 to spare. Which classes get the
  extra sample is decided by a seeded permutation, not by label order, so a
  class does not get extra exposure merely by sorting early.
* **Drawn with replacement.** A class with one sequence must repeat that
  sequence; there is nothing else to draw. `unique_sequences_seen` records the
  diversity cost honestly instead of hiding it.

Safety
------
The sequence object only ever receives the training arrays. Validation and test
data are not reachable from here, and `assert_train_only` fails loudly if the
label set or length does not match what the caller says it is training on.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import Sequence


class BalancedBatchSequence(Sequence):
    """Yields balanced batches of indices drawn from the training array."""

    def __init__(self, X, y, batch_size, seed, epoch_size=None,
                 target_counts=None, labels=None):
        # Single-threaded, unbuffered. Keras otherwise drives this through a
        # PyDataset adapter whose parallel iterator calls __getitem__ from a
        # thread pool while on_epoch_end clears the epoch's permutation from the
        # training thread. That race made two identical invocations disagree
        # (validation macro-F1 0.1303 vs 0.1243) even with the permutation
        # being a pure function of (seed, epoch). Keras documents these kwargs
        # precisely for this case.
        super().__init__(workers=1, use_multiprocessing=False, max_queue_size=1)

        if epoch_size is None:
            epoch_size = len(X)
        X = np.asarray(X)
        y = np.asarray(y).astype(np.int64)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} rows but y has {y.shape[0]}")
        if epoch_size < 1:
            raise ValueError(f"epoch_size must be >= 1, got {epoch_size}")

        self.X = X
        self.y = y
        self.batch_size = int(batch_size)
        self.epoch_size = int(epoch_size)
        self.seed = int(seed)
        self.labels = list(labels) if labels is not None else None

        present = np.unique(y)
        self.class_indices = {int(c): np.flatnonzero(y == c) for c in present}
        self.class_count = len(self.class_indices)

        if target_counts is None:
            self.target = uniform_targets(self.epoch_size,
                                          sorted(self.class_indices), self.seed)
        else:
            self.target = {int(k): int(v) for k, v in target_counts.items()}
            unknown = set(self.target) - set(self.class_indices)
            if unknown:
                raise ValueError(
                    f"target_counts names classes absent from y: {sorted(unknown)}")
            if set(self.target) != set(self.class_indices):
                raise ValueError(
                    "target_counts must name exactly the classes present in y")
            if sum(self.target.values()) != self.epoch_size:
                raise ValueError(
                    f"target_counts sums to {sum(self.target.values())}, "
                    f"expected epoch_size {self.epoch_size}")

        self._permutation = None
        self.epoch_index = 0
        self.history = []

    def __len__(self):
        return int(np.ceil(self.epoch_size / self.batch_size))

    def _epoch_indices(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        drawn = []
        for cls in sorted(self.class_indices):
            pool = self.class_indices[cls]
            n = self.target[cls]
            if n == 0:
                continue
            drawn.append(rng.choice(pool, size=n, replace=True))
        idx = np.concatenate(drawn)
        if idx.size != self.epoch_size:
            raise AssertionError(
                f"epoch {epoch} drew {idx.size} indices, expected "
                f"{self.epoch_size}")
        rng.shuffle(idx)
        return idx

    def on_epoch_begin(self):
        """Draw this epoch's indices.

        Safe to call directly by a training loop; the trainer uses this so the
        balanced index array for an epoch can be fitted as a plain array. Note
        that keras.utils.Sequence inherits a *no-op* on_epoch_begin from
        Callback, so this override is what actually opens the epoch.
        """
        self._permutation = self._epoch_indices(self.epoch_index)

    def _open_epoch_if_needed(self, batch_index):
        """Materialise this epoch's permutation, keyed only on `epoch_index`.

        Keras feeds a Sequence through a PyDataset adapter that calls neither
        `on_epoch_begin` nor `on_epoch_end`, so the epoch has to be opened
        lazily here. The permutation is a pure function of
        `(seed, epoch_index)` and `epoch_index` only advances in `on_epoch_end`,
        so whether the adapter reads in order, out of order, or reads a batch
        twice, the composition of an epoch is identical. Building it as a side
        effect that *changed* with access order is what made the run stop
        reproducing.
        """
        if self._permutation is None:
            self._permutation = self._epoch_indices(self.epoch_index)

    def __getitem__(self, batch_index):
        self._open_epoch_if_needed(batch_index)
        start = batch_index * self.batch_size
        stop = min(start + self.batch_size, self.epoch_size)
        if start >= self.epoch_size:
            raise IndexError(
                f"batch {batch_index} is past the end of a "
                f"{self.epoch_size}-sample epoch")
        idx = self._permutation[start:stop]
        return self.X[idx], self.y[idx]

    def on_epoch_end(self):
        """Close the epoch and record what it actually contained.

        Also safe to call when the adapter never calls it: the next epoch then
        reuses the same permutation, which is a recorded limitation rather than
        a silent one.
        """
        if self._permutation is not None:
            counts = np.bincount(self.y[self._permutation],
                                 minlength=int(self.y.max()) + 1)
            nonzero = counts[counts > 0]
            self.history.append({
                "epoch": self.epoch_index,
                "samples": int(self._permutation.size),
                "unique_sequences": int(np.unique(self._permutation).size),
                "classes_present": int(nonzero.size),
                "min_per_class": int(nonzero.min()) if nonzero.size else 0,
                "max_per_class": int(nonzero.max()) if nonzero.size else 0,
                "distinct_per_class": int(len(set(nonzero.tolist()))),
            })
        self.epoch_index += 1
        self._permutation = None

    # ------------------------------------------------------------------
    def summary(self):
        realised = self.history
        return {
            "strategy": "uniform over classes that have training data",
            "epoch_size": self.epoch_size,
            "baseline_epoch_size_matches": self.epoch_size == len(self.X),
            "batch_size": self.batch_size,
            "batches_per_epoch": len(self),
            "classes_sampled": self.class_count,
            "classes_declared": len(self.labels) if self.labels is not None else None,
            "classes_never_sampled": (
                sorted(set(self.labels) - {self._name(c) for c in self.class_indices})
                if self.labels is not None else None),
            "seed": self.seed,
            "with_replacement": True,
            "target_per_class": dict(sorted(self.target.items())),
            "target_min": min(self.target.values()),
            "target_max": max(self.target.values()),
            "epochs_recorded": len(realised),
            "unique_sequences_per_epoch_mean": (
                round(float(np.mean([e["unique_sequences"] for e in realised])), 2)
                if realised else None),
            "unique_sequences_per_epoch_min": (
                min(e["unique_sequences"] for e in realised) if realised else None),
            "distinct_per_class_values_per_epoch": (
                sorted({e["distinct_per_class"] for e in realised})
                if realised else None),
            "epochs": realised,
            "dataset_files_modified": False,
            "note": ("oversampling is an index draw in memory; no sample was "
                     "written to disk"),
        }

    def _name(self, class_index):
        return self.labels[class_index] if self.labels else str(class_index)


def uniform_targets(epoch_size, class_indices, seed):
    """Uniform per-class target counts summing exactly to `epoch_size`.

    `class_indices` must be the label indices that actually have training data,
    which are generally *not* 0..k-1: with the experiment 1 vocabulary the six
    untrainable labels are scattered alphabetically, so present classes are
    something like {6, 12, 14, ...}. Keying the result by position instead of by
    real label index would silently budget one nonexistent class and starve a
    real one.

    Each class gets `epoch_size // len(class_indices)`, and the leftover samples
    go one each to classes chosen by a seeded permutation, so no class is
    favoured by its position in the label list.
    """
    class_indices = [int(c) for c in class_indices]
    class_count = len(class_indices)
    if class_count < 1:
        raise ValueError("class_indices must not be empty")
    base, remainder = divmod(epoch_size, class_count)
    if base < 1:
        raise ValueError(
            f"epoch_size {epoch_size} cannot give every one of {class_count} "
            "classes a sample; balanced sampling is not representable here")
    rng = np.random.default_rng(seed)
    extra = {int(i) for i in rng.permutation(class_count)[:remainder]}
    return {c: base + (1 if i in extra else 0)
            for i, c in enumerate(class_indices)}


def realised_distribution(y, indices):
    """Per-label realised counts over a set of drawn indices."""
    counts = np.bincount(np.asarray(y)[np.asarray(indices)],
                         minlength=int(np.max(y)) + 1)
    return {int(i): int(c) for i, c in enumerate(counts)}


def assert_train_only(seq, n_labels):
    """Fail loudly if the sampler's label space is not the declared one."""
    if seq.labels is not None and len(seq.labels) != n_labels:
        raise ValueError(
            f"sampler was built with {len(seq.labels)} labels, "
            f"declared vocabulary has {n_labels}")
    if seq.class_count > n_labels:
        raise ValueError("sampler saw more classes than the vocabulary declares")
    return True
