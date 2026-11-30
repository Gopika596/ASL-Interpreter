"""Experiment 3 tests: the matched-arm comparison cannot quietly become something
else.

Two things this file exists to prevent, both of which have already happened in
this repository once:

  1. a run labelled one thing and fitted on another. Arm A must be exactly the
     files arm B contains minus the auxiliary ones, resolved on disk, with all
     100 labels kept in both heads even where arm A has no example;
  2. the held-out test split leaking into an experiment that is not allowed to
     evaluate on it. That is pinned structurally, by walking the AST of both
     experiment-3 scripts and asserting no call ever asks the loader for `test`,
     rather than by trusting a docstring.

It also pins the measurement logic itself, so a later edit to a scope definition
cannot quietly change what a number means.
"""
from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.experiment1 import source_selection as ss
from ml_pipeline.training.experiment3 import audit_auxiliary as audit
from ml_pipeline.training.experiment3 import evaluate_arms as ev
from ml_pipeline.training.experiment3 import train_source_arms as tr

REPO = Path(__file__).resolve().parents[2]
EXP100 = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
EXP3 = REPO / "ml_pipeline" / "training" / "experiment3"


# --------------------------------------------------------------------------- #
# the arms are two source modes and nothing else
# --------------------------------------------------------------------------- #

def test_arms_are_the_two_declared_source_modes():
    assert tr.ARMS == {"arm_a_official_only": "official-only",
                       "arm_b_official_plus_auxiliary": "official+auxiliary"}
    assert set(tr.ARMS.values()) <= set(ss.SOURCE_MODES)


def test_seeds_are_identical_for_both_arms_and_predeclared():
    assert tr.SEEDS == (42, 7, 123)
    assert len(set(tr.SEEDS)) == len(tr.SEEDS)


def test_recipe_is_experiment_1s_own_recipe_not_a_retype():
    assert tr.recipe_from_experiment1() == tr.recipe_from_prior()


def test_checkpoint_selector_is_experiment_1s_class():
    """Not a re-implementation: the same object, so 'selected on validation
    macro-F1' is the same code path in both experiments."""
    from ml_pipeline.training.experiment1 import train_baseline as e1
    assert tr.ValF1 is e1.ValF1
    assert tr.build is e1.build
    assert tr.class_weights is e1.class_weights


def test_architecture_functions_are_imported_not_redefined():
    src = ast.parse((EXP3 / "train_source_arms.py").read_text(encoding="utf-8"))
    defined = {n.name for n in ast.walk(src)
               if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert not {"build", "class_weights", "class_weights_balanced"} & defined


# --------------------------------------------------------------------------- #
# the held-out test split cannot be reached from this experiment
# --------------------------------------------------------------------------- #

def _loader_calls(script):
    """Every call to load_evaluation_arrays / load_split in a script, as
    (splits_seen, modes_seen) source-level facts."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = getattr(f, "attr", None) or getattr(f, "id", None)
        if name not in ("load_evaluation_arrays", "load_split",
                        "load_training_arrays"):
            continue
        args = [a.value for a in node.args
                if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        out.append((name, args))
    return out


@pytest.mark.parametrize("script", ["train_source_arms.py", "evaluate_arms.py"])
def test_no_experiment3_script_asks_the_loader_for_test(script):
    for name, args in _loader_calls(EXP3 / script):
        assert "test" not in args, f"{script} loads the test split via {name}"


@pytest.mark.parametrize("script", ["train_source_arms.py", "evaluate_arms.py"])
def test_experiment3_scripts_mention_no_test_file_path(script):
    """A crude but effective pin: nothing in these scripts builds a path under
    a test split directory."""
    tree = ast.parse((EXP3 / script).read_text(encoding="utf-8"))
    literals = [n.value for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in literals
                if s.startswith("test/") or "official/test" in s]


def test_evaluation_arrays_still_refuse_train():
    with pytest.raises(ss.SourceSelectionError):
        ss.load_evaluation_arrays(EXP100, "train", ["A"])


def test_training_arrays_take_no_split_argument():
    """Structurally: the train-only entry point has no split parameter, so
    validation or test sequences cannot be handed to it by mistake."""
    sig = inspect.signature(ss.load_training_arrays)
    assert "split" not in sig.parameters
    assert list(sig.parameters) == ["data_dir", "mode", "labels", "manifest",
                                    "flat_source"]


# --------------------------------------------------------------------------- #
# the real dataset: exact inventory, nesting, and label space
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def real_selection():
    a = ss.resolve_split_files(EXP100, "train", "official-only")
    b = ss.resolve_split_files(EXP100, "train", "official+auxiliary")
    return a, b


def test_real_counts_are_705_and_896(real_selection):
    a, b = real_selection
    assert len(a.samples) == 705
    assert len(b.samples) == 896
    assert len([s for s in b.samples if s.source == "auxiliary"]) == 191


def test_arm_a_is_exactly_arm_b_minus_the_auxiliary_files(real_selection):
    a, b = real_selection
    pa = {s.relative_path for s in a.samples}
    pb = {s.relative_path for s in b.samples}
    assert pa < pb
    assert pb - pa == {s.relative_path for s in b.samples
                       if s.source == "auxiliary"}
    assert len(pb - pa) == 191


def test_both_arms_keep_all_100_labels(real_selection):
    labels = ss.read_manifest(EXP100)["classes"]
    assert len(labels) == 100
    for mode in ("official-only", "official+auxiliary"):
        _, y, kept, _ = ss.load_training_arrays(EXP100, mode, labels)
        assert len(y) == len(kept)
        assert int(y.max()) < 100
        assert all(labels[y[i]] == kept[i].gloss for i in range(len(y)))


def test_six_labels_are_untrained_in_arm_a_and_none_in_arm_b():
    labels = ss.read_manifest(EXP100)["classes"]
    _, _, ka, sa = ss.load_training_arrays(EXP100, "official-only", labels)
    _, _, kb, sb = ss.load_training_arrays(EXP100, "official+auxiliary", labels)
    assert sa["classes_with_zero_samples"] == ["PLEASE", "RIGHT", "WATER",
                                               "WHO", "WOMAN", "WRITE"]
    assert sb["classes_with_zero_samples"] == []


def test_auxiliary_reaches_only_34_of_100_classes():
    labels = ss.read_manifest(EXP100)["classes"]
    _, _, _, sb = ss.load_training_arrays(EXP100, "official+auxiliary", labels)
    _, _, _, sa = ss.load_training_arrays(EXP100, "official-only", labels)
    added = {g: sb["per_class_counts"].get(g, 0) - sa["per_class_counts"].get(g, 0)
             for g in labels}
    assert sum(1 for v in added.values() if v > 0) == 34
    assert sum(v for v in added.values() if v > 0) == 191


def test_per_class_count_arithmetic_holds_on_the_real_data():
    labels = ss.read_manifest(EXP100)["classes"]
    _, _, _, sa = ss.load_training_arrays(EXP100, "official-only", labels)
    _, _, _, sb = ss.load_training_arrays(EXP100, "official+auxiliary", labels)
    assert sum(sa["per_class_counts"].values()) == 705
    assert sum(sb["per_class_counts"].values()) == 896


# --------------------------------------------------------------------------- #
# audit helpers
# --------------------------------------------------------------------------- #

def test_nearest_neighbour_matches_brute_force():
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(7, 30, 63))
    R = rng.normal(size=(11, 30, 63))
    qy = rng.integers(0, 3, size=7)
    ry = rng.integers(0, 3, size=11)
    d, same, idx = audit.nearest_neighbour(Q, qy, R, ry)
    for i in range(len(Q)):
        brute = np.linalg.norm(R.reshape(len(R), -1) - Q[i].reshape(-1), axis=1)
        assert d[i] == pytest.approx(brute.min(), abs=1e-8)
        assert idx[i] == brute.argmin()
        assert bool(same[i]) == (ry[brute.argmin()] == qy[i])


def test_nearest_neighbour_is_not_the_lower_bound_of_the_norm_identity():
    """Regression pin. A distance built from |q||r| instead of <q,r> reports a
    tiny number for every pair and silently destroys the leakage audit, because
    two unrelated 30-frame sequences look identical under it."""
    rng = np.random.default_rng(1)
    Q = rng.normal(size=(3, 30, 63))
    R = rng.normal(size=(5, 30, 63))
    d, _, _ = audit.nearest_neighbour(
        Q, np.zeros(3, int), R, np.zeros(5, int))
    assert (d > 1.0).all(), "distances are implausibly small"


def test_duplicate_report_separates_within_label_from_cross_label():
    hashes = {"train/official/A/a.npy": "h1", "train/official/A/b.npy": "h1",
              "train/auxiliary/B/c.npy": "h1", "train/official/C/d.npy": "h2"}
    labels = {"train/official/A/a.npy": "A", "train/official/A/b.npy": "A",
              "train/auxiliary/B/c.npy": "B", "train/official/C/d.npy": "C"}
    r = audit.duplicate_report(hashes, labels)
    assert r["duplicate_clusters"] == 1
    assert r["duplicate_files"] == 3
    assert r["largest_cluster"] == 3
    assert r["clusters_within_one_label"] == 0
    assert r["clusters_spanning_different_labels"] == 1
    assert sorted(r["cross_label_clusters"][0]) == [
        "train/auxiliary/B/c.npy", "train/official/A/a.npy",
        "train/official/A/b.npy"]


def test_duplicate_report_finds_nothing_when_everything_is_unique():
    hashes = {f"f{i}.npy": f"h{i}" for i in range(5)}
    r = audit.duplicate_report(hashes, {k: "A" for k in hashes})
    assert r["duplicate_clusters"] == 0
    assert r["largest_cluster"] == 1
    assert r["pass"] if "pass" in r else True


def test_motion_of_a_constant_sequence_is_zero():
    x = np.ones((30, 63), dtype=np.float32)
    assert audit.motion(x) == (0.0, 0.0, 30)


def test_motion_reports_live_frames_not_padding():
    x = np.zeros((30, 63), dtype=np.float32)
    x[:4] = (np.arange(4)[:, None] + 1.0)
    padded, unpadded, live = audit.motion(x)
    assert live == 4
    assert padded > 0 and unpadded > 0


def test_motion_counts_an_all_zero_frame_as_padding():
    """A zero frame is indistinguishable from the pad region once the tensor is
    30x63, so `live` under-counts by design. Pinned so the convention is not
    mistaken for a bug."""
    x = np.ones((30, 63), dtype=np.float32)
    x[3] = 0.0
    assert audit.motion(x)[2] == 29


# --------------------------------------------------------------------------- #
# metric and scope logic
# --------------------------------------------------------------------------- #

def test_scope_metrics_restricts_samples_and_averages_over_the_scope():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    m = ev.scope_metrics(y, p, [0, 1])
    assert m["classes"] == 2
    assert m["samples"] == 4
    assert m["accuracy"] == pytest.approx(3 / 4)
    # class 0: 1 TP, 1 FN -> F1 2/3.  class 1: 2 TP, 1 FP -> F1 2*(2/3)*1/(2/3+1) = 0.8
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2, abs=1e-4)
    # class 2 is in the split but outside the scope, so it cannot dilute the mean
    assert ev.scope_metrics(y, p, [0, 1, 2])["macro_f1"] < m["macro_f1"]


def test_scope_metrics_on_an_empty_scope_is_not_a_division_error():
    m = ev.scope_metrics(np.array([0, 1]), np.array([0, 1]), [])
    assert m["samples"] == 0 and m["accuracy"] is None


def test_agg_reports_mean_std_and_range():
    a = ev.agg([{"x": 0.1}, {"x": 0.3}], "x")
    assert a["mean"] == pytest.approx(0.2)
    assert a["std"] == pytest.approx(0.1)
    assert a["min"] == 0.1 and a["max"] == 0.3
    assert a["per_seed"] == [0.1, 0.3]


def test_agg_on_a_missing_metric_is_none_not_zero():
    """A scope with no samples must not read as a score of 0.0, which would look
    like a catastrophic regression."""
    a = ev.agg([{"x": None}], "x")
    assert a["mean"] is None and a["std"] is None


def test_derive_scopes_uses_train_and_val_only():
    labels = ["A", "B", "C", "D"]
    val = {"A": 2, "B": 1, "C": 0, "D": 3}
    a_counts = {"A": 12, "B": 3, "C": 0, "D": 4}
    b_counts = {"A": 12, "B": 12, "C": 1, "D": 4}
    scopes, groups = ev.derive_scopes(labels, val, a_counts, b_counts)
    assert scopes["SELECTION_has_val_example"] == [0, 1, 3]
    assert scopes["FIXED29_union_train_floor_10"] == [0, 1]
    assert scopes["OWN_FLOOR_arm_a"] == [0]
    assert scopes["OWN_FLOOR_arm_b"] == [0, 1]
    assert groups["classes_with_auxiliary_data"] == [1, 2]
    assert groups["classes_without_auxiliary_data"] == [0, 3]
    assert groups["classes_crossing_floor_10_only_with_auxiliary"] == [1]


def test_union_of_the_two_arms_is_not_their_sum():
    """Arm B's file set contains arm A's, so summing the per-class counts would
    double-count every official sequence and silently widen the scope."""
    labels = ["A"]
    scopes, _ = ev.derive_scopes(labels, {"A": 1}, {"A": 30}, {"A": 40})
    assert scopes["FIXED29_union_train_floor_10"] == [0]
    # both readings agree here, so use the case that separates them
    scopes2, _ = ev.derive_scopes(["A"], {"A": 1}, {"A": 8}, {"A": 12})
    assert scopes2["OWN_FLOOR_arm_a"] == []
    assert scopes2["OWN_FLOOR_arm_b"] == [0]
    assert scopes2["FIXED29_union_train_floor_10"] == [0]


def test_derive_scopes_on_the_real_dataset_reproduces_the_manifest_29():
    manifest = ss.read_manifest(EXP100)
    labels = list(manifest["classes"])
    _, _, _, sa = ss.load_training_arrays(EXP100, "official-only", labels)
    _, _, _, sb = ss.load_training_arrays(EXP100, "official+auxiliary", labels)
    scopes, _ = ev.derive_scopes(labels, manifest["per_class_counts"]["val"],
                                 sa["per_class_counts"], sb["per_class_counts"])
    derived = sorted(labels[i] for i in scopes["FIXED29_union_train_floor_10"])
    assert derived == sorted(manifest["measurement_scope"]["measurable_classes"])
    assert len(scopes["SELECTION_has_val_example"]) == 69


def test_group_means_scores_only_the_requested_classes():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    g = ev.group_means(y, p, [0, 1])
    assert g["classes"] == 2 and g["val_samples"] == 4
    # class 0: 1 TP, 1 FN -> F1 2/3.  class 1: 2 TP, 1 FP -> F1 0.8
    assert g["mean_f1"] == pytest.approx((2 / 3 + 0.8) / 2, abs=1e-4)
    assert ev.group_means(y, p, []) is None


# --------------------------------------------------------------------------- #
# artifacts, when the run has produced them
# --------------------------------------------------------------------------- #

ARTIFACTS = [
    "data_audit.json", "training_config.json", "source_manifest.json",
    "validation_metrics.json", "validation_results.json", "comparison.json",
    "per_class_inventory.csv", "per_class_validation.csv",
    "auxiliary_provenance.csv", "curves.csv",
    "confusion_matrix_arm_a_official_only.csv",
    "confusion_matrix_arm_b_official_plus_auxiliary.csv",
]
OUT = REPO / "ml_pipeline" / "models" / "exp_100_official_aux"


@pytest.mark.parametrize("name", ARTIFACTS)
def test_expected_artifact_exists(name):
    assert (OUT / name).is_file(), f"{name} was not written"


def test_recorded_configuration_keeps_the_experiment_honest():
    cfg = json.loads((OUT / "training_config.json").read_text(encoding="utf-8"))
    src = json.loads((OUT / "source_manifest.json").read_text(encoding="utf-8"))
    assert cfg["num_classes"] == 100
    assert cfg["labels_dropped_from_vocabulary"] == []
    assert cfg["test_split_read"] is False
    assert cfg["hyperparameters_tuned_in_this_experiment"] is False
    assert cfg["seeds_identical_for_both_arms"] is True
    assert cfg["seeds"] == list(tr.SEEDS)
    assert src["test_split_read"] is False
    assert src["arm_file_sets_are_strictly_nested"] is True
    assert sorted(e["split"] for e in src["splits_read_by_this_run"]) == \
        ["train", "train", "val"]


def test_every_arm_checkpoint_has_100_outputs_recorded():
    metrics = json.loads((OUT / "validation_metrics.json").read_text(
        encoding="utf-8"))
    for arm, d in metrics["arms"].items():
        assert d["parameter_count"] == 242788, arm
        assert len(d["per_seed"]) == len(tr.SEEDS)
        for r in d["per_seed"]:
            assert r["checkpoint_sha256"]
            assert r["checkpoint_bytes"] > 0


def test_arm_a_reproduces_experiment_1s_recorded_validation_numbers():
    """Arm A is experiment 1's configuration. Seeds 42 and 7 must land on the
    values in the experiment 1 report; if they do not, the code path drifted and
    the comparison is no longer against that reference."""
    metrics = json.loads((OUT / "validation_metrics.json").read_text(
        encoding="utf-8"))
    rows = {r["seed"]: r for r in
            metrics["arms"]["arm_a_official_only"]["per_seed"]}
    assert rows[42]["val_macro_f1_measurable"] == 0.1151
    assert rows[42]["best_epoch"] == 29
    assert rows[7]["val_macro_f1_measurable"] == 0.1548
    assert rows[7]["best_epoch"] == 38


def test_comparison_records_no_test_use():
    cmp_ = json.loads((OUT / "comparison.json").read_text(encoding="utf-8"))
    assert cmp_["test_split_read"] is False
    assert cmp_["test_used_for_any_decision"] is False
    assert cmp_["both_arms_scored_on_identical_arrays"] is True
    assert cmp_["evaluated_on"] == "official MS-ASL validation split only"
    assert cmp_["interpretation_limits"]