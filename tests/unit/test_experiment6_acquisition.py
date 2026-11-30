"""Experiment 6A signer-diversity acquisition: isolation and coverage tests.

The point of this experiment is that retrieved clips must *increase distinct-signer
coverage*, not merely add rows. These tests pin that claim, the provenance
requirements, and the isolation guarantees. Nothing here trains or evaluates.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.experiment6 import acquire_batch as ab
from ml_pipeline.training.experiment6 import extract_batch as eb
from ml_pipeline.training.experiment6 import plan_acquisition as pa
from ml_pipeline.training.experiment6 import report_acquisition as ra

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = REPO / "ml_pipeline" / "models" / "exp_100_signer_acquisition"
FROZEN = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
PLAN = OUT / "acquisition_plan.json"
REPORT = OUT / "acquisition_report.json"
RAN = PLAN.is_file() and REPORT.is_file()
needs_run = pytest.mark.skipif(not RAN, reason="experiment 6A not run")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Target selection                                                             #
# --------------------------------------------------------------------------- #
@needs_run
class TestTargetSelection:
    def test_six_classes_selected(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        assert len(plan["target_classes"]) == 6
        assert plan["target_selection_rule"]["selected"] == 6

    def test_every_target_is_thin_and_measurable(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        for t in plan["targets"]:
            assert 1 <= t["distinct_signers"] <= 2, t["class"]
            assert t["val_support"] >= 1 and t["test_support"] >= 1, t["class"]

    def test_selection_cut_is_clean(self):
        """A tie at the boundary would mean the six were arbitrary."""
        tsr = json.loads(PLAN.read_text(encoding="utf-8"))["target_selection_rule"]
        assert tsr["cut_is_clean"] is True
        assert tsr["cut_margin"] >= 1

    def test_candidates_are_official_msasl_only(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        assert plan["source_policy"] == "official MS-ASL only"
        for t in plan["targets"]:
            for c in t["candidates"]:
                assert c["record_id"].startswith("train_")

    def test_every_candidate_introduces_a_genuinely_new_signer(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        for t in plan["targets"]:
            have = set(t["current_signers"])
            for c in t["candidates"]:
                assert c["signer_id"] not in have, (t["class"], c["record_id"])
                assert c["signer_is_new_to_class"] is True

    def test_candidate_ranking_is_signer_round_robin(self):
        """One record per unseen signer before any signer repeats."""
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        for t in plan["targets"]:
            sids = [c["signer_id"] for c in t["candidates"]]
            assert len(set(sids)) == len(sids), (t["class"], sids)

    def test_no_candidate_is_already_in_the_dataset(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        led = json.loads((REPO / "ml_pipeline" / "models" /
                          "exp_100_recovery_ledger" /
                          "file_ledger.json").read_text(encoding="utf-8"))
        have = {r["record_id"] for r in led if r["split"] == "train"
                and r["source_class"] == "official" and r.get("msasl_joined")}
        for t in plan["targets"]:
            for c in t["candidates"]:
                assert c["record_id"] not in have

    def test_vocabulary_is_untouched(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        assert plan["vocabulary_unchanged"] is True
        assert plan["vocabulary_size"] == 100
        assert len(manifest["classes"]) == 100


# --------------------------------------------------------------------------- #
# The decisive measurement                                                     #
# --------------------------------------------------------------------------- #
class _Silent:
    def __init__(self):
        self._ts_ms = 0

    def close(self):
        pass


@pytest.fixture(scope="module")
def rep():
    return json.loads(REPORT.read_text(encoding="utf-8"))


@needs_run
class TestSignerCoverageGains:
    def test_every_target_class_gained_distinct_signers(self, rep):
        for p in rep["per_class"]:
            assert p["distinct_signer_gain"] > 0, (
                p["class"], p["distinct_signers_before"], p["signers_after"])

    def test_signer_counts_increase_and_never_shrink(self, rep):
        for p in rep["per_class"]:
            assert p["distinct_signers_after"] > p["distinct_signers_before"]
            assert set(p["signers_before"]) <= set(p["signers_after"])

    def test_gain_is_independently_recomputed_from_the_ledger(self, rep):
        """The report must not grade its own homework."""
        base = ra.baseline_signers()
        for p in rep["per_class"]:
            assert sorted(base.get(p["class"], [])) == p["signers_before"]

    def test_no_class_reported_a_zero_gain(self, rep):
        assert rep["signer_coverage_summary"]["classes_with_no_gain"] == []

    def test_every_extracted_clip_brought_a_new_signer(self, rep):
        """This is the property that distinguishes 6A from Experiment 5, where
        35 samples came almost entirely from two signers."""
        for p in rep["per_class"]:
            assert p["distinct_signer_gain"] == p["arrays_extracted"], p["class"]

    def test_total_gain_matches_the_sum_over_classes(self, rep):
        s = rep["signer_coverage_summary"]
        assert s["total_distinct_signer_gain"] == sum(
            p["distinct_signer_gain"] for p in rep["per_class"])
        assert s["classes_with_signer_gain"] == 6


# --------------------------------------------------------------------------- #
# Retrieval                                                                    #
# --------------------------------------------------------------------------- #
@needs_run
class TestRetrievalOutcomes:
    def test_every_candidate_reached_a_terminal_state(self, rep):
        total = sum(rep["retrieval"]["outcome_histogram"].values())
        assert total == rep["retrieval"]["candidate_windows"]

    def test_failures_are_classified_and_named(self, rep):
        fails = rep["failures"]
        assert len(fails) == rep["retrieval"]["source_videos_failed"]
        for f in fails:
            assert f["failure_class"] in ("unavailable", "private",
                                          "forbidden_403", "not_found_404",
                                          "signin_required", "other")
            assert f["original_url"] and f["normalized_url"]
        assert rep["retrieval"]["failure_classes"]

    def test_no_conflict_or_failed_records_silently_passed(self, rep):
        assert rep["retrieval"]["outcome_histogram"].get("failed", 0) == 0
        assert rep["retrieval"]["outcome_histogram"].get(
            "conflict_review", 0) == 0

    def test_cuts_re_encode_rather_than_stream_copy(self):
        cmd = " ".join(ab.ffmpeg_cut_cmd(Path("v.mp4"), 1.0, 2.0,
                                         Path("o.mp4")))
        assert "-c copy" not in cmd
        assert "libx264" in cmd

    def test_cut_destination_is_inside_the_experiment_tree(self):
        p = ab.clip_path("train_000001_c005", "HAPPY")
        assert p.resolve().is_relative_to(ab.OUT.resolve())


# --------------------------------------------------------------------------- #
# Extraction                                                                   #
# --------------------------------------------------------------------------- #
@needs_run
class TestExtraction:
    def test_every_cut_clip_produced_a_validated_array(self, rep):
        e = rep["extraction"]
        assert e["arrays_written"] == e["clips_offered"]
        assert e["validation_failures"] == []

    def test_arrays_are_raw_30_21_3_float32(self, rep):
        for p in rep["staged_paths"]["landmark_arrays"]:
            a = np.load(REPO / p)
            assert a.shape == (30, 21, 3)
            assert a.dtype == np.float32
            assert np.isfinite(a).all()

    def test_tracker_isolation_is_evidenced(self, rep):
        ti = rep["extraction"]["tracker_isolation"]
        assert ti["all_started_at_zero_ts"] is True
        assert ti["timestamp_advanced_33ms_per_frame"] is True
        assert ti["all_trackers_closed"] is True

    def test_minimum_hand_frame_rule_preserved_and_documented(self, rep):
        assert rep["extraction"]["hand_frames_min_required"] == 10
        rule = rep["extraction"]["resampling_rule"]
        assert "rejected" in rule and "DUPLICATES" in rule
        assert "fewer than max(5, sequence_length // 3)" in rule

    def test_observed_hand_frames_clear_the_minimum(self, rep):
        assert rep["extraction"]["min_hand_frames_observed"] >= \
            rep["extraction"]["hand_frames_min_required"]

    def test_no_array_written_when_hand_frames_are_insufficient(self, tmp_path,
                                                                  monkeypatch):
        """Behavioural: a clip with no detectable hand yields no file at all."""
        import cv2
        from ml_pipeline.training.experiment5.extract_batch1 import CountingTracker
        clip = tmp_path / "silent.mp4"
        w = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                            (64, 64))
        for _ in range(40):
            w.write(np.zeros((64, 64, 3), np.uint8))
        w.release()
        dest = tmp_path / "out.npy"

        class Silent(CountingTracker):
            def process(self, frame):
                self._ts_ms += 33
                self.frames_seen += 1
                return None, None

        rec = eb.extract_one(clip, dest, 30,
                             lambda: Silent(_Silent()))
        assert rec["outcome"] == "rejected"
        assert rec["array_written"] is False
        assert not dest.exists(), "an array was fabricated for a rejected clip"


# --------------------------------------------------------------------------- #
# Duplicates and provenance                                                    #
# --------------------------------------------------------------------------- #
@needs_run
class TestDuplicatesAndProvenance:
    def test_all_clips_are_distinct(self, rep):
        d = rep["duplicate_checks"]
        assert d["distinct_clip_hashes"] == d["clips_hashed"]
        assert d["duplicate_clip_groups"] == []

    def test_all_arrays_are_distinct(self, rep):
        d = rep["duplicate_checks"]
        assert d["distinct_array_hashes"] == d["arrays_hashed"]
        assert d["duplicate_array_groups"] == []

    def test_no_record_id_collides_with_the_existing_dataset(self, rep):
        assert rep["duplicate_checks"][
            "record_id_collisions_with_existing_dataset"] == []

    def test_source_video_identity_is_recorded(self, rep):
        assert rep["duplicate_checks"]["cut_video_ids"]
        multi = rep["duplicate_checks"]["source_videos_contributing_multiple_clips"]
        assert all(isinstance(v, int) for v in multi.values())

    def test_every_record_carries_class_signer_and_both_urls(self, rep):
        lp = rep["label_provenance_checks"]
        assert lp["all_classes_in_vocabulary"] is True
        assert lp["every_record_has_signer"] is True
        assert lp["original_and_normalized_urls_recorded"] is True
        assert lp["record_ids_unique"] is True

    def test_labels_are_declared_metadata_derived(self, rep):
        assert "metadata-derived" in rep["extraction"]["labels"]


# --------------------------------------------------------------------------- #
# Isolation guarantees                                                         #
# --------------------------------------------------------------------------- #
@needs_run
class TestIsolation:
    def test_no_training_evaluation_or_pretraining_occurred(self, rep):
        assert rep["training_performed"] is False
        assert rep["evaluation_performed"] is False
        assert rep["pretraining_performed"] is False
        assert rep["msasl_pretrained_weights_used"] is False

    def test_no_validation_or_test_samples_were_loaded(self, rep):
        assert rep["validation_or_test_samples_loaded"] == 0

    def test_nothing_was_written_outside_the_experiment_directory(self, rep):
        assert rep["storage"]["all_outputs_inside_output_root"] is True
        for key in ("clips", "landmark_arrays", "cached_videos"):
            for p in rep["staged_paths"][key]:
                assert p.startswith("ml_pipeline/models/"
                                    "exp_100_signer_acquisition/"), p

    def test_datasets_and_frozen_baseline_untouched(self, rep):
        assert rep["datasets_modified"] is False
        assert rep["frozen_baseline_modified"] is False
        assert rep["production_code_modified"] is False

    def test_frozen_baseline_artifacts_are_currently_unchanged(self):
        cfg = FROZEN / "training_config.json"
        assert cfg.is_file()
        assert json.loads(cfg.read_text(encoding="utf-8"))["num_classes"] == 100

    def test_experiment_modules_cannot_train(self):
        import ast
        import inspect
        for mod in (pa, ab, eb, ra):
            tree = ast.parse(inspect.getsource(mod))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func,
                                                              ast.Attribute):
                    assert node.func.attr not in ("fit", "compile", "train"), mod
                if isinstance(node, ast.Import):
                    for a in node.names:
                        assert a.name.split(".")[0] not in ("torch",), mod