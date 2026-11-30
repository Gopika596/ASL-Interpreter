"""Tests for experiment 2's balanced batch sampler.

Two properties matter and both are pinned here:

* the sampler really is balanced, and deterministic for a fixed seed, so a
  reported delta is a property of the method and not of a lucky draw;
* it cannot widen the vocabulary, cannot lose a label that has data, and never
  sees anything but the array it was handed.

The honesty property matters just as much: balanced sampling over a
distribution containing 37 singleton labels can only repeat sequences, so
`unique_sequences_per_epoch` is asserted to be *below* the baseline epoch size.
That loss of diversity is the mechanism by which this treatment could hurt, so
it must be visible in the tests rather than discovered in the results.
"""
import numpy as np
import pytest

from ml_pipeline.training.experiment2.balanced_sampling import (
    BalancedBatchSequence,
    assert_train_only,
    realised_distribution,
    uniform_targets,
)

REPO_TRAIN = 705
N_LABELS = 100


def toy_y(counts):
    y = []
    for label_index, c in enumerate(counts):
        y.extend([label_index] * c)
    return np.array(y, dtype=np.int64)


def toy_X(n):
    rng = np.random.default_rng(0)
    return rng.random((n, 4, 3)).astype("float32")


# ---------------------------------------------------------------------------
# uniform_targets
# ---------------------------------------------------------------------------

def test_uniform_targets_sum_exactly_to_epoch_size():
    t = uniform_targets(705, list(range(94)), seed=42)
    assert sum(t.values()) == 705


def test_uniform_targets_differ_by_at_most_one():
    t = uniform_targets(705, list(range(94)), seed=42)
    assert max(t.values()) - min(t.values()) <= 1
    assert min(t.values()) == 7
    assert max(t.values()) == 8


def test_uniform_targets_are_uniform_not_merely_proportional():
    """The whole point: the 36-sample class gets the same budget as a singleton."""
    t = uniform_targets(705, list(range(94)), seed=42)
    assert set(t.values()) == {7, 8}


def test_uniform_targets_are_keyed_by_real_label_index_not_position():
    """The present classes are scattered label indices, not 0..k-1."""
    present = [6, 12, 14, 91]
    t = uniform_targets(10, present, seed=1)
    assert set(t) == set(present)
    assert sum(t.values()) == 10


def test_uniform_targets_are_seed_deterministic():
    a = uniform_targets(705, list(range(94)), 42)
    b = uniform_targets(705, list(range(94)), 42)
    assert a == b


def test_uniform_targets_remainder_does_not_follow_label_order():
    """Which classes get the 8th sample must not be alphabetical bias."""
    present = list(range(94))
    a = set(k for k, v in uniform_targets(705, present, 42).items() if v == 8)
    b = set(k for k, v in uniform_targets(705, present, 7).items() if v == 8)
    assert a != b


def test_uniform_targets_rejects_an_epoch_too_small_to_balance():
    with pytest.raises(ValueError, match="cannot give every one"):
        uniform_targets(10, list(range(94)), seed=42)


def test_uniform_targets_rejects_an_empty_class_list():
    with pytest.raises(ValueError, match="must not be empty"):
        uniform_targets(10, [], seed=42)


# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------

def test_epoch_draw_is_balanced_over_the_skewed_distribution():
    counts = [36, 30, 30, 29, 27, 1, 1, 1, 1, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, batch_size=8, seed=42,
                                epoch_size=len(y), labels=[str(i) for i in range(10)])
    idx = seq._epoch_indices(0)
    realised = realised_distribution(y, idx)
    present = [c for c in counts if c > 0]
    assert len(realised) == len(present)
    assert max(realised.values()) - min(realised.values()) <= 1


def test_each_class_gets_a_full_budget_not_its_proportional_share():
    counts = [36, 1, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, batch_size=4, seed=42,
                                epoch_size=len(y))
    idx = seq._epoch_indices(0)
    realised = realised_distribution(y, idx)
    assert set(realised.values()) == {12, 13}
    assert realised[0] in (12, 13) and realised[1] in (12, 13)


def test_singleton_class_repeats_its_only_sequence():
    y = toy_y([4, 1, 4, 4])
    seq = BalancedBatchSequence(toy_X(len(y)), y, batch_size=8, seed=42,
                                epoch_size=len(y))
    idx = seq._epoch_indices(0)
    singleton_positions = np.flatnonzero(y == 1)
    drawn = idx[np.isin(idx, singleton_positions)]
    assert drawn.size == 3
    assert len(set(drawn.tolist())) == 1


def test_unique_sequences_are_fewer_than_the_baseline_epoch_size():
    """Balancing spends the same budget on fewer real recordings."""
    counts = [36] + [1] * 37 + [2] * 22 + [5] * 10 + [25] * 25
    y = toy_y(counts)
    n = len(y)
    seq = BalancedBatchSequence(toy_X(n), y, batch_size=32, seed=42,
                                epoch_size=n)
    seq.on_epoch_begin()
    seq.on_epoch_end()
    rec = seq.history[-1]
    assert rec["samples"] == n
    assert rec["unique_sequences"] < n


def test_batches_cover_the_epoch_exactly_once():
    counts = [5, 3, 2, 1, 1, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, batch_size=4, seed=42,
                                epoch_size=len(y))
    seq.on_epoch_begin()
    seen = np.concatenate([seq[i][0] for i in range(len(seq))])
    assert seen.shape[0] == len(y)


def test_last_batch_is_the_remainder_not_a_short_epoch():
    counts = [7, 3, 1, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, batch_size=5, seed=42,
                                epoch_size=len(y))
    seq.on_epoch_begin()
    sizes = [seq[i][0].shape[0] for i in range(len(seq))]
    assert sum(sizes) == len(y)
    assert sizes[-1] == len(y) % 5 or len(y) % 5 == 0


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_same_seed_gives_the_identical_index_stream():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    X = toy_X(len(y))
    a = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
    b = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
    assert np.array_equal(a._epoch_indices(0), b._epoch_indices(0))
    assert np.array_equal(a._epoch_indices(9), b._epoch_indices(9))


def test_different_seed_gives_a_different_stream():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    X = toy_X(len(y))
    a = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
    b = BalancedBatchSequence(X, y, 4, seed=7, epoch_size=len(y))
    assert not np.array_equal(a._epoch_indices(0), b._epoch_indices(0))


def test_epochs_differ_from_each_other_within_a_run():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42, epoch_size=len(y))
    assert not np.array_equal(seq._epoch_indices(0), seq._epoch_indices(1))


def test_repeat_construction_reproduces_a_full_multi_epoch_run():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    X = toy_X(len(y))

    def run():
        seq = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
        out = []
        for _ in range(5):
            seq.on_epoch_begin()
            out.append(seq._permutation.copy())
            seq.on_epoch_end()
        return out

    for a, b in zip(run(), run()):
        assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# Vocabulary safety
# ---------------------------------------------------------------------------

def test_sampler_never_invents_a_label_it_does_not_have():
    """A label with no training sequence cannot be sampled, by construction."""
    y = toy_y([4, 4, 0, 4, 0, 4])
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42,
                                epoch_size=len(y))
    idx = seq._epoch_indices(0)
    assert set(np.unique(y[idx]).tolist()) == {0, 1, 3, 5}


def test_summary_lists_the_labels_never_sampled():
    labels = [f"W{i}" for i in range(N_LABELS)]
    y = toy_y([4, 2, 1, 1])
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42,
                                epoch_size=len(y), labels=labels)
    s = seq.summary()
    assert s["classes_sampled"] == 4
    assert s["classes_declared"] == N_LABELS
    assert len(s["classes_never_sampled"]) == N_LABELS - 4
    assert "W0" not in s["classes_never_sampled"]
    assert "W2" not in s["classes_never_sampled"]
    assert "W4" in s["classes_never_sampled"]


def test_assert_train_only_rejects_a_mismatched_vocabulary():
    y = toy_y([4, 2, 1, 1])
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42,
                                epoch_size=len(y), labels=[f"W{i}" for i in range(10)])
    assert assert_train_only(seq, 10) is True
    with pytest.raises(ValueError, match="declared vocabulary has"):
        assert_train_only(seq, 100)


# ---------------------------------------------------------------------------
# Malformed input
# ---------------------------------------------------------------------------

def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError, match="rows but y has"):
        BalancedBatchSequence(toy_X(10), toy_y([5, 4]), batch_size=2, seed=1,
                              epoch_size=10)


def test_target_counts_not_covering_the_present_classes_is_rejected():
    y = toy_y([4, 2, 1, 1])
    with pytest.raises(ValueError, match="exactly the classes present"):
        BalancedBatchSequence(toy_X(len(y)), y, 4, seed=1, epoch_size=8,
                              target_counts={0: 2, 1: 2})


def test_target_counts_summing_wrong_is_rejected():
    y = toy_y([4, 2, 1, 1])
    with pytest.raises(ValueError, match="expected epoch_size"):
        BalancedBatchSequence(toy_X(len(y)), y, 4, seed=1, epoch_size=8,
                              target_counts={0: 3, 1: 3, 2: 1, 3: 2})


def test_target_counts_naming_an_absent_class_is_rejected():
    y = toy_y([4, 2, 1, 1])
    with pytest.raises(ValueError, match="absent from y"):
        BalancedBatchSequence(toy_X(len(y)), y, 4, seed=1, epoch_size=8,
                              target_counts={0: 2, 1: 2, 2: 2, 9: 2})


# ---------------------------------------------------------------------------
# The real experiment 1 distribution
# ---------------------------------------------------------------------------

def test_real_distribution_cannot_be_balanced_over_all_100_labels():
    """The honest ceiling: 6 of 100 labels have nothing to sample."""
    labels = [f"W{i}" for i in range(N_LABELS)]
    # Mirrors the experiment 1 shape exactly: 6 untrainable, 37 singletons,
    # 22 scarce, 10 thin, 25 adequate, summing to the 705-sequence epoch.
    counts = ([0] * 6 + [1] * 37 + [2] * 22 + [5] * 10
              + [23] * 24 + [22] * 1)
    assert len(counts) == N_LABELS
    assert sum(counts) == REPO_TRAIN
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, 32, seed=42,
                                epoch_size=len(y), labels=labels)
    s = seq.summary()
    assert s["classes_sampled"] == 94
    assert len(s["classes_never_sampled"]) == 6
    assert s["epoch_size"] == REPO_TRAIN
    assert s["target_max"] - s["target_min"] <= 1


def test_permutation_is_a_pure_function_of_seed_and_epoch():
    """Keras reads batches out of order, so the draw cannot depend on access.

    Rebuilding for the same epoch_index must give the same array every time,
    otherwise an out-of-order read changes what an epoch contains.
    """
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    X = toy_X(len(y))
    seq = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
    seq.on_epoch_end.__self__  # bound method exists; keep the intent explicit
    first = seq._epoch_indices(3)
    for _ in range(4):
        assert np.array_equal(seq._epoch_indices(3), first)


def test_out_of_order_reads_do_not_change_an_epoch():
    """Reading batches in reverse must yield the same rows as reading in order."""
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    X = toy_X(len(y))
    seq = BalancedBatchSequence(X, y, 4, seed=42, epoch_size=len(y))
    seq.on_epoch_begin()
    forward = [seq[i][0] for i in range(len(seq))]
    reverse = [seq[i][0] for i in reversed(range(len(seq)))]
    for a, b in zip(forward, reversed(reverse)):
        assert np.array_equal(a, b)


def test_repeated_reads_within_an_epoch_are_stable():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42,
                                epoch_size=len(y))
    seq.on_epoch_begin()
    first = seq[1][0].copy()
    for _ in range(5):
        assert np.array_equal(seq[1][0], first)


def test_on_epoch_end_advances_to_a_fresh_epoch():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42,
                                epoch_size=len(y))
    seq.on_epoch_begin()
    first = seq._permutation.copy()
    seq.on_epoch_end()
    assert seq._permutation is None
    seq.on_epoch_begin()
    assert not np.array_equal(seq._permutation, first)
    assert seq.epoch_index == 1


def test_indexing_past_the_epoch_is_refused():
    y = toy_y([7, 3, 1, 1])
    seq = BalancedBatchSequence(toy_X(len(y)), y, 5, seed=42,
                                epoch_size=len(y))
    seq.on_epoch_begin()
    with pytest.raises(IndexError, match="past the end"):
        seq[len(seq) + 5]


def test_epoch_size_defaults_to_the_baseline_epoch_size():
    counts = [9, 4, 1, 1, 2, 2, 3, 1]
    y = toy_y(counts)
    seq = BalancedBatchSequence(toy_X(len(y)), y, 4, seed=42)
    assert seq.summary()["baseline_epoch_size_matches"] is True
    assert seq.epoch_size == len(y)
