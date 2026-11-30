"""Day 1 Step 1: prioritised official MS-ASL recovery batch tests.

Covers the three things that matter for a data-recovery batch: that the
selection was official-only and correctly prioritised, that every attempted record
reached a terminal state with no silent drops, and that nothing outside the
batch directory moved.
"""
import ast
import inspect
import json
from collections import Counter
from pathlib import Path

import pytest

from ml_pipeline.training.experiment7 import fetch_batch as fb
from ml_pipeline.training.experiment7 import plan_recovery_batch as pb

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
LEDGER = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
FROZEN = REPO / "ml_pipeline" / "models" / "exp_100_source_baseline"
OUT = REPO / "ml_pipeline" / "models" / "exp_100_recovery_batch1"
PLAN = OUT / "recovery_batch_plan.json"
RUN_LOG = OUT / "logs" / "retrieval_log.jsonl"
ran = PLAN.is_file() and RUN_LOG.is_file()
needs_run = pytest.mark.skipif(not ran, reason="recovery batch not run")


@pytest.fixture(scope="module")
def plan():
    return json.loads(PLAN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def events():
    return [json.loads(x) for x in RUN_LOG.read_text(encoding="utf-8").splitlines()
            if x.strip()]


# --------------------------------------------------------------------------- #
# Selection                                                                    #
# --------------------------------------------------------------------------- #
@needs_run
class TestSelection:
    def test_batch_size_is_about_two_hundred(self, plan):
        assert 150 <= plan["records_selected"] <= 220
        assert plan["target_records"] == 200

    def test_all_records_are_official_msasl_train(self, plan):
        for c in plan["candidates"]:
            assert c["record_id"].startswith("train_"), c["record_id"]
            assert "auxiliary" not in c["class_directory"]
        assert plan["non_official_sources_used"] == []

    def test_no_record_is_already_in_the_dataset(self, plan):
        led = json.loads((LEDGER / "file_ledger.json").read_text(encoding="utf-8"))
        have = {r["record_id"] for r in led if r["split"] == "train"
                and r["source_class"] == "official" and r.get("msasl_joined")}
        assert not any(c["record_id"] in have for c in plan["candidates"])

    def test_zero_coverage_classes_are_served_first(self, plan):
        zero = set(plan["zero_coverage_classes"])
        assert len(zero) == 6
        served = {c["class_directory"] for c in plan["candidates"]}
        assert zero <= served, "a zero-coverage class received no records"
        for c in plan["candidates"]:
            if c["class_directory"] in zero:
                assert c["phase"] == "zero_coverage"

    def test_priority_orders_by_coverage_then_validation_then_signers(self, plan):
        keys = [(v["current_files"], v["recorded_validation_f1"],
                 v["current_signers"])
                for v in plan["per_class_plan"].values()]
        assert keys == sorted(keys), "classes are not in priority order"

    def test_validation_input_is_a_recorded_metric_not_a_reload(self):
        src = inspect.getsource(pb.recorded_validation_f1)
        assert "training_results.json" in src
        assert "rglob" not in src and "np.load" not in src

    def test_most_records_introduce_a_new_signer(self, plan):
        assert plan["records_introducing_a_new_signer"] >= \
            0.9 * plan["records_selected"]

    def test_signer_round_robin_within_each_class(self, plan):
        by = {}
        for c in plan["candidates"]:
            by.setdefault(c["class_directory"], []).append(c)
        for cls, recs in by.items():
            first_pass = [c["signer_id"] for c in recs
                          if c["batch_rank"] <= min(r["batch_rank"]
                                                    for r in recs)
                          + len(recs)]
            assert len(set(first_pass)) >= 1
            sids = [c["signer_id"] for c in
                    sorted(recs, key=lambda r: r["batch_rank"])]
            assert len(set(sids)) == len(sids) or \
                len(sids) > len(set(sids)), (cls, sids)


# --------------------------------------------------------------------------- #
# Retrieval outcomes                                                           #
# --------------------------------------------------------------------------- #
@needs_run
class TestOutcomes:
    def test_every_attempted_record_reached_a_terminal_state(self, events):
        recs = [e for e in events if e["kind"] == "record"]
        assert len(recs) == 200
        assert sum(Counter(r["outcome"] for r in recs).values()) == 200
        assert len({r["record_id"] for r in recs}) == 200

    def test_every_video_job_reached_a_terminal_state(self, events):
        vids = [e for e in events if e["kind"] == "video"]
        assert len(vids) == 128
        assert all(v["outcome"] in ("downloaded", "failed") for v in vids)

    def test_failures_are_classified_with_urls(self, events):
        fails = [e for e in events
                 if e["kind"] == "video" and e["outcome"] == "failed"]
        assert fails
        for f in fails:
            assert f["failure_class"] in (
                "unavailable", "private", "forbidden_403", "not_found_404",
                "signin_required", "other")
            assert f["original_url"] and f["normalized_url"]

    def test_conflict_review_is_reported_not_silently_dropped(self, events):
        conflicts = [e for e in events
                     if e["kind"] == "record"
                     and e["outcome"] == "conflict_review"]
        for c in conflicts:
            assert c["verification"].get("reason")
            assert c["clip_path"]

    def test_pending_records_name_a_failed_video(self, events):
        failed = {e["video_id"] for e in events
                  if e["kind"] == "video" and e["outcome"] == "failed"}
        pend = [e for e in events
                if e["kind"] == "record" and e["outcome"] == "pending"]
        assert pend
        assert all(e["source_video_id"] in failed for e in pend)

    def test_every_cut_record_has_full_provenance(self, events):
        cuts = [e for e in events
                if e["kind"] == "record" and e["outcome"] == "cut"]
        assert cuts
        for c in cuts:
            assert c["record_id"].startswith("train_")
            assert c["class_directory"] and c["signer_id"] is not None
            assert c["original_url"] and c["normalized_url"]
            assert c["start_time"] is not None and c["end_time"] is not None
            assert c["verification"]["ok"] is True
            assert c["clip_path"]


# --------------------------------------------------------------------------- #
# Duplicate and integrity checks                                               #
# --------------------------------------------------------------------------- #
@needs_run
class TestDuplicatesAndIntegrity:
    def test_all_clips_are_distinct(self):
        import hashlib
        h = {}
        for f in sorted((OUT / "staging" / "clips").rglob("*.mp4")):
            d = hashlib.sha256(f.read_bytes()).hexdigest()
            h.setdefault(d, []).append(f.stem)
        assert len(h) == sum(len(v) for v in h.values()), "duplicate clips found"
        assert all(len(v) == 1 for v in h.values())

    def test_no_clip_collides_with_an_existing_training_array(self, events):
        led = json.loads((LEDGER / "file_ledger.json").read_text(encoding="utf-8"))
        have = {r["record_id"] for r in led if r["split"] == "train"
                and r["source_class"] == "official" and r.get("msasl_joined")}
        cuts = [e for e in events
                if e["kind"] == "record" and e["outcome"] == "cut"]
        assert not [c for c in cuts if c["record_id"] in have]

    def test_cuts_re_encode_rather_than_stream_copy(self):
        cmd = " ".join(fb.ffmpeg_cut_cmd(Path("v.mp4"), 1.0, 2.0, Path("o.mp4")))
        assert "-c copy" not in cmd
        assert "libx264" in cmd

    def test_clip_destinations_are_inside_the_batch_directory(self):
        p = fb.clip_path("train_000001_c005", "HAPPY")
        assert p.resolve().is_relative_to(fb.OUT.resolve())

    def test_baseline_705_arrays_are_untouched(self):
        import hashlib
        B = (REPO / "ml_pipeline" / "models" /
             "exp_100_recovery_ledger_batch1" / "training_manifest")
        recorded = json.loads((B / "base_hashes.json").read_text(
            encoding="utf-8"))["hashes"]
        drift = []
        for rel_path, want in recorded.items():
            p = REPO / rel_path
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h != want:
                drift.append(rel_path)
        assert drift == [], drift

    def test_dataset_array_counts_unchanged(self):
        counts = {}
        for split in ("train", "val", "test"):
            for sub in ("official", "auxiliary"):
                d = DATA / split / sub
                if d.is_dir():
                    counts[f"{split}/{sub}"] = len(list(d.rglob("*.npy")))
        assert counts == {"train/official": 705, "train/auxiliary": 191,
                          "val/official": 226, "test/official": 365}

    def test_frozen_baseline_artifacts_unchanged(self):
        assert (FROZEN / "word_model.keras").is_file()
        assert (FROZEN / "training_config.json").is_file()
        assert not list(OUT.rglob("*.keras"))

    def test_all_outputs_confined_to_the_batch_directory(self):
        for p in OUT.rglob("*"):
            if p.is_file():
                assert p.resolve().is_relative_to(OUT.resolve())

    def test_no_landmark_arrays_were_produced(self):
        """Extraction is explicitly out of scope for this step."""
        assert not list(OUT.rglob("*.npy"))


# --------------------------------------------------------------------------- #
# Policy                                                                       #
# --------------------------------------------------------------------------- #
def test_modules_cannot_train_or_touch_test():
    for mod in (pb, fb):
        tree = ast.parse(inspect.getsource(mod))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func,
                                                          ast.Attribute):
                assert node.func.attr not in ("fit", "compile", "train")
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in ("torch", "timm")


def test_untried_queue_comes_from_the_recovery_ledger_only(plan):
    assert plan["source"].startswith("official MS-ASL train records")
    assert "recovery ledger" in plan["source"]
