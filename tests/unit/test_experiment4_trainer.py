"""Experiment 4 trainer tests: fairness invariants, isolation, and the gate.

An arm comparison is only interpretable if the arms differ in exactly one thing.
These tests assert that structurally — that the recipe, class weighting,
checkpoint selection and seeding are the *same code objects* as experiment 1's,
that the only structural difference is the input width, that the trainer cannot
reach the test split, and that it writes only to its own model directory.
"""
import inspect
from pathlib import Path

import pytest

from ml_pipeline.training.experiment1 import source_selection as ss
from ml_pipeline.training.experiment1 import train_baseline as tb
from ml_pipeline.training.experiment4 import trajectory_features as tfeats
from ml_pipeline.training.experiment4 import train_traj as tt

REPO = Path(__file__).resolve().parents[2]
PROTECTED = (
    REPO / "app",
    REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100",
    REPO / "ml_pipeline" / "models" / "final100",
    REPO / "ml_pipeline" / "models" / "exp_100_source_baseline",
    REPO / "ml_pipeline" / "models" / "exp_100_balanced",
    REPO / "ml_pipeline" / "models" / "exp_100_official_aux",
)


# --------------------------------------------------------------------------- #
# Held identical by import, not by retyping                                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["Recipe", "ValF1", "class_weights",
                                 "recipe_from_prior", "save_checkpoint",
                                 "file_sha256"])
def test_recipe_objects_are_imported_from_experiment1_not_copied(name):
    """A retyped copy could silently drift; an import cannot."""
    assert getattr(tt, name) is getattr(tb, name)


def test_experiment1_is_not_redefined_here():
    src = inspect.getsource(tt)
    assert "class Recipe" not in src
    assert "def class_weights" not in src
    assert "class ValF1" not in src


# --------------------------------------------------------------------------- #
# Architecture: identical but for the input width                             #
# --------------------------------------------------------------------------- #
def test_build_model_matches_experiment1_at_width_63():
    """A0 must be the reference architecture, not a lookalike."""
    recipe = tb.recipe_from_prior()
    reference = tb.build(recipe, 100)
    ours = tt.build_model(recipe, 100, tfeats.A0_DIM)

    assert ours.count_params() == reference.count_params()
    assert len(ours.layers) == len(reference.layers)
    for a, b in zip(ours.layers, reference.layers):
        assert type(a) is type(b), (type(a), type(b))
        assert a.get_config().keys() == b.get_config().keys()
        for key, value in b.get_config().items():
            if key == "name":
                continue
            assert a.get_config()[key] == value, key


def test_build_model_keeps_the_masking_layer_and_output_width():
    recipe = tb.recipe_from_prior()
    for arm, width in tfeats.ARM_FEATURE_DIM.items():
        model = tt.build_model(recipe, 100, width)
        assert isinstance(model.layers[0], tt.layers.Masking)
        assert model.layers[0].get_config()["mask_value"] == 0.0
        assert model.layers[-1].units == 100, arm
        assert model.output_shape[-1] == 100, arm


def test_wider_arms_add_only_input_weights_to_the_first_layer():
    """The treatment is an input-width change, not a capacity change.

    An extra 6 input channels add 6 * hidden recurrent-gate weights to the
    first LSTM and nothing anywhere else. If that identity ever breaks, A1 and
    A2 are no longer parameter-matched to A0 and the control is void.
    """
    recipe = tb.recipe_from_prior()
    base = tt.build_model(recipe, 100, tfeats.A0_DIM)
    wider = tt.build_model(recipe, 100, tfeats.A1_DIM)
    expected = tfeats.BLOCK_DIM * recipe.hidden * 4
    assert wider.count_params() - base.count_params() == expected


def test_arms_declare_the_widths_the_builder_uses():
    assert tfeats.ARM_FEATURE_DIM == {"A0": 63, "A1": 69, "A2": 69}
    assert tfeats.ARMS == ("A0", "A1", "A2")
    assert set(tfeats.ARM_DESCRIPTION) == set(tfeats.ARMS)


# --------------------------------------------------------------------------- #
# Protocol                                                                     #
# --------------------------------------------------------------------------- #
def test_seeds_are_42_and_7():
    assert tt.SEEDS == (42, 7)
    assert tt.main.__defaults__ is None  # argparse, not a hidden seed default


def test_source_mode_is_official_only():
    assert tt.SOURCE_MODE == "official-only"
    assert tt.SOURCE_MODE in ss.SOURCE_MODES


def test_label_space_is_guarded_at_100():
    src = inspect.getsource(tt.main)
    assert "expected a 100-class label space" in src
    assert "NURSE is missing from the declared label space" in src
    assert 'manifest["classes"]' in src


def test_trainer_records_the_frozen_label_space_per_arm():
    src = inspect.getsource(tt.main)
    assert '"word_labels.json"' in src
    assert '"frozen_candidate.json"' in src


# --------------------------------------------------------------------------- #
# Test-split containment                                                       #
# --------------------------------------------------------------------------- #
def test_trainer_never_resolves_the_test_split():
    """The test split is only ever *compared against*, never passed in.

    The two bare ``"test"`` literals in the trainer are the audit-log guards
    that detect whether a test file was read. Every other occurrence of the word
    is part of a longer key such as ``test_read_during_training``. If a literal
    ever stopped being the right-hand side of ``==``, that would be a new code
    path to the test split, so the shape of every occurrence is pinned.
    """
    src = inspect.getsource(tt)
    guard = 'e["split"] == "test"'
    guards = src.count(guard)
    assert guards == 2, "the selection and comparison records each audit once"
    residual = src.replace(guard, "")
    assert '"test"' not in residual and "'test'" not in residual

    # Scoped to the executable body: the module docstring names the resolver,
    # but the trainer reaches the data only through the two pinned entry points.
    body = inspect.getsource(tt.main)
    assert "resolve_matched_files" not in body
    assert "load_matched_evaluation_arrays" not in body
    assert "ms.load_matched_training" in body
    assert "ms.load_matched_validation" in body


def test_trainer_takes_no_split_argument():
    assert "split" not in inspect.signature(tt.main).parameters


def test_trainer_reports_test_split_read_from_the_loader_audit():
    src = inspect.getsource(tt.main)
    assert 'e["split"] == "test"' in src


# --------------------------------------------------------------------------- #
# Isolation                                                                    #
# --------------------------------------------------------------------------- #
def test_output_directory_is_the_experiment4_model_dir_only():
    assert tt.OUT == REPO / "ml_pipeline" / "models" / "exp_100_trajectory"
    assert not any(str(tt.OUT).startswith(str(p)) for p in PROTECTED)


def test_trainer_does_not_write_into_a_protected_tree():
    src = inspect.getsource(tt)
    for banned in ("mkdir(parents=True, exist_ok=True)\n    DATA",
                   "shutil.move", "shutil.rmtree", "unlink()", "np.save("):
        assert banned not in src


def test_experiment4_imports_nothing_from_production_inference():
    src = inspect.getsource(tt)
    assert "app.ml.predictor" not in src
    assert "app.api" not in src


# --------------------------------------------------------------------------- #
# Predeclared gate                                                             #
# --------------------------------------------------------------------------- #
def _metrics(a0, a1, a2, std=0.01, per_seed=None):
    out = {}
    for arm, mean in (("A0", a0), ("A1", a1), ("A2", a2)):
        rows = per_seed[arm] if per_seed else [mean, mean]
        out[arm] = {
            "val_macro_f1_trainable_scope_mean": mean,
            "val_macro_f1_trainable_scope_std": std,
            "per_seed": [{"val_macro_f1_trainable_scope": v} for v in rows],
        }
    return out


def test_gate_requires_beating_both_controls():
    """A1 beating only the placebo is not a result, and beating only A0 is not
    either: the control exists to absorb the parameter-count change."""
    assert tt.evaluate_gate(_metrics(0.10, 0.12, 0.11))["gate_passed"] is True
    assert tt.evaluate_gate(_metrics(0.10, 0.12, 0.13))["gate_passed"] is False
    assert tt.evaluate_gate(_metrics(0.14, 0.12, 0.11))["gate_passed"] is False


def test_gate_fails_on_a_tie_because_the_rule_is_strict():
    gate = tt.evaluate_gate(_metrics(0.12, 0.12, 0.11))
    assert gate["gate_passed"] is False
    assert gate["A1_beats_A0"] is False


def test_gate_reports_the_seed_spread_and_whether_the_margin_clears_it():
    """A margin smaller than the observed seed spread is a direction, not an
    effect, and the artifact has to say so without the caller interpreting it."""
    gate = tt.evaluate_gate(_metrics(0.100, 0.105, 0.100, std=0.02))
    assert gate["gate_passed"] is True
    assert gate["margin_exceeds_seed_spread"] is False
    gate = tt.evaluate_gate(_metrics(0.100, 0.130, 0.100, std=0.02))
    assert gate["margin_exceeds_seed_spread"] is True


def test_gate_reports_per_seed_consistency():
    per_seed = {"A0": [0.10, 0.20], "A1": [0.12, 0.19], "A2": [0.11, 0.21]}
    gate = tt.evaluate_gate(_metrics(0.15, 0.155, 0.16, per_seed=per_seed))
    assert gate["per_seed_consistency"]["A1_beats_A0_per_seed"] == [True, False]
    assert gate["gate_passed"] is False


def test_gate_is_incomplete_until_all_three_arms_ran():
    for partial in (_metrics(0.10, 0.12, 0.11) | {"A2": None},
                    {"A0": _metrics(0.10, 0.12, 0.11)["A0"]}):
        gate = tt.evaluate_gate(partial)
        assert "gate_passed" not in gate
        assert "INCOMPLETE" in gate["next_action"]
        assert gate["opened"] is False


def test_gate_never_authorises_test_evaluation_by_itself():
    gate = tt.evaluate_gate(_metrics(0.10, 0.12, 0.11))
    assert gate["opened"] is False
    assert gate["test_evaluated"] is False
    assert "authorisation" in gate["next_action"]


def test_criterion_does_not_treat_the_historical_baseline_as_evidence():
    assert "NOT evidence" in tt.PREDECLARED_CRITERION["gate_rule"]
    assert "A0" in tt.PREDECLARED_CRITERION["gate_rule"]
    assert "A2" in tt.PREDECLARED_CRITERION["gate_rule"]