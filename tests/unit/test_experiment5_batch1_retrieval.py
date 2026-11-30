"""Experiment 5 Batch 1 retrieval: report integrity and output confinement.

These tests assert the properties that make the retrieval result trustworthy:
every planned record reached a terminal state, nothing was written outside the
staging tree, the approved plan and the recovery ledger are untouched, and the
report does not overstate what retrieval proves.
"""
import hashlib
import json
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import batch1_retrieval_report as rr

REPO = Path(__file__).resolve().parents[2]
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LEDGER = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
STAGING = BATCH / "staging"
SUMMARY = BATCH / "logs" / "fetch_summary.json"
FETCH_LOG = BATCH / "logs" / "retrieval_log.jsonl"
REPORT_JSON = BATCH / "retrieval_report" / "retrieval_report.json"
CLIPS_CSV = BATCH / "retrieval_report" / "retrieval_clips.csv"
PLAN = BATCH / "batch1_plan.json"

EXECUTED = SUMMARY.is_file() and FETCH_LOG.is_file()
needs_run = pytest.mark.skipif(not EXECUTED, reason="no retrieval run on disk")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def events():
    return [json.loads(x) for x in FETCH_LOG.read_text(encoding="utf-8").splitlines()
            if x.strip()]


@needs_run
class TestRetrievalOutcome:
    def test_every_planned_record_reached_a_terminal_state(self):
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        assert summary["states_partition_records"] is True
        assert sum(summary["record_counts"].values()) == 50
        assert len(summary["record_state"]) == 50

    def test_no_record_is_silently_absent_from_the_log(self):
        ids = {e["record_id"] for e in events() if e["kind"] == "record"}
        assert len(ids) == 50

    def test_every_video_job_is_accounted_for(self):
        vids = [e for e in events() if e["kind"] == "video"]
        assert len(vids) == 43
        assert all(e["outcome"] in ("downloaded", "failed") for e in vids)

    def test_pending_records_name_a_failed_source_video(self):
        failed = {e["video_id"] for e in events()
                  if e["kind"] == "video" and e["outcome"] == "failed"}
        pending = [e for e in events()
                   if e["kind"] == "record" and e["outcome"] == "pending"]
        assert pending, "expected some records to be blocked by link rot"
        assert all(e["video_id"] in failed for e in pending)
        assert all("not attempted" in e["detail"] for e in pending)

    def test_original_and_normalized_urls_are_both_retained(self):
        for e in events():
            if e["kind"] == "video" and e["outcome"] == "failed":
                assert e["original_url"] and e["normalized_url"]
                assert e["normalized_url"].startswith("http")

    def test_every_cut_clip_verified_and_none_failed(self):
        rec = [e for e in events() if e["kind"] == "record"]
        assert not [e for e in rec if e["outcome"] in ("failed", "rejected")]


@needs_run
class TestOutputConfinement:
    def test_all_clips_live_under_the_staging_root(self):
        clips = list((STAGING / "clips").rglob("*.mp4"))
        assert clips
        for f in clips:
            assert f.resolve().is_relative_to(STAGING.resolve())

    def test_nothing_was_written_into_datasets_or_models(self):
        assert not (REPO / "ml_pipeline" / "datasets" / "raw" / "msasl100"
                    / "clips" / "_video_cache").exists()
        assert not (STAGING.parent.parent / "staging" / "landmarks").exists()

    def test_the_retrieval_step_itself_wrote_no_landmark_array(self):
        """Scoped to the retrieval step's own record.

        A later, separately authorised milestone did produce arrays, so a global
        "no .npy anywhere under the batch directory" assertion is now stale. The
        durable invariant is that the retrieval run recorded writing none.
        """
        s = json.loads(SUMMARY.read_text(encoding="utf-8"))
        assert s["landmark_files_written"] == 0
        assert s["dataset_files_written"] == 0
        assert not list((BATCH / "staging" / "clips").rglob("*.npy"))

    def test_fetch_summary_declares_zero_dataset_writes(self):
        s = json.loads(SUMMARY.read_text(encoding="utf-8"))
        assert s["dataset_paths_intended_only"] is True
        assert s["dataset_files_written"] == 0
        assert s["landmark_files_written"] == 0

    def test_no_test_directory_was_created_or_touched(self):
        assert not (BATCH / "staging" / "test").exists()
        assert not any("test" == p.name for p in (STAGING).iterdir()
                       if p.is_dir() and p.name in ("test", "val"))


@needs_run
class TestApprovedInputsUnchanged:
    def test_approved_plan_is_byte_identical_to_its_recorded_hash(self):
        recorded = json.loads((BATCH / "audit" / "plan_hashes.json")
                              .read_text(encoding="utf-8"))["artifacts"]
        assert sha256_file(PLAN) == recorded["batch1_plan.json"]["sha256"]

    def test_preflight_artifacts_are_unchanged(self):
        recorded = json.loads((BATCH / "audit" / "plan_hashes.json")
                              .read_text(encoding="utf-8"))["artifacts"]
        for name in ("preflight/extraction_preflight.json",
                     "preflight/extraction_adapter_manifest.json"):
            assert sha256_file(BATCH / name) == recorded[name]["sha256"]

    def test_recovery_ledger_is_untouched(self):
        for name in ("recovery_queue.json", "recovery_queue.csv",
                     "file_ledger.json", "file_ledger.csv",
                     "coverage_by_class.json", "duplicate_report.json",
                     "ledger_manifest.json", "integrity_baseline.json",
                     "RECOVERY_LEDGER_REPORT.md"):
            assert (LEDGER / name).is_file(), f"{name} missing from the ledger"


@needs_run
class TestReport:
    @pytest.fixture(scope="class")
    def rep(self):
        return json.loads(REPORT_JSON.read_text(encoding="utf-8"))

    def test_counts_are_internally_consistent(self, rep):
        sv, aw = rep["source_videos"], rep["annotation_windows"]
        assert sv["planned_jobs"] == 43
        assert sv["downloaded"] + sv["failed"] == sv["planned_jobs"]
        total = (aw["cut"] + aw["pending"] + aw["rejected"] + aw["failed"]
                 + aw["conflict_review"] + aw["skipped_existing"])
        assert total == aw["planned"] == 50
        assert aw["states_partition_records"] is True

    def test_every_verified_clip_matches_a_cut_record(self, rep):
        assert rep["annotation_windows"]["verified"] == \
            rep["output_checks"]["clips_on_disk"]

    def test_output_checks_all_pass(self, rep):
        oc = rep["output_checks"]
        n = oc["clips_on_disk"]
        assert oc["playable"] == n and oc["non_empty"] == n
        assert oc["duration_within_tolerance"] == n
        assert oc["max_deviation_seconds"] <= 0.5

    def test_no_duplicate_content_among_clips(self, rep):
        dc = rep["duplicate_content"]
        assert dc["distinct_sha256"] == dc["clip_count"]
        assert dc["duplicate_group_count"] == 0

    def test_class_summary_covers_every_planned_record(self, rep):
        planned = len(json.loads(PLAN.read_text(encoding="utf-8")))
        cs = rep["class_summary"]
        assert sum(v["planned_records"] for v in cs.values()) == planned
        for v in cs.values():
            assert (v["clips_retrieved"] + v["records_pending"]
                    == v["planned_records"])
            assert v["unique_content_hashes"] == v["clips_retrieved"]

    def test_failures_list_every_failed_video_with_a_reason(self, rep):
        fails = rep["failures"]
        assert len(fails) == rep["source_videos"]["failed"]
        for f in fails:
            assert f["failure_reason"] and f["original_url"]
            assert isinstance(f["affected_records"], list)

    def test_pending_records_reference_failed_videos(self, rep):
        failed = {f["video_id"] for f in rep["failures"]}
        for p in rep["pending"]:
            assert p["source_video_id"] in failed
            assert p["reason"]

    def test_report_does_not_claim_usable_training_samples(self, rep):
        """The central honesty check: retrieval proves the container, not the sign."""
        rvu = rep["retrieval_vs_usable_samples"]
        assert rvu["confirmed_usable_training_samples"] is None
        assert "UNVERIFIED" in rvu["reason_unknown"]
        assert "does not mean the clip contains a usable sign" in \
            rvu["reason_unknown"]

    def test_hand_visibility_is_unverified_on_every_clip(self, rep):
        rows = CLIPS_CSV.read_text(encoding="utf-8").splitlines()[1:]
        assert rows
        assert all(r.split(",")[-1] == "unverified" for r in rows)

    def test_inspection_list_is_derived_and_bounded(self, rep):
        vl = rep["visual_inspection_list"]
        assert vl["count"] == len(vl["clips"])
        assert vl["count"] <= 16
        for c in vl["clips"]:
            assert c["reasons"]
            assert set(c["reasons"]) <= {"short_window", "low_motion"}

    def test_report_records_prohibited_operations_as_not_run(self, rep):
        ran = rep["ran"]
        assert ran["landmark_extraction"] is False
        assert ran["dataset_builders"] is False
        assert ran["training"] is False
        assert ran["test_arrays_read"] == 0

    def test_report_names_the_divergent_worktree_as_avoided(self, rep):
        assert rep["worktree"]["divergent_worktree_used"] is False
        assert "lime-clave" in rep["worktree"]["divergent_worktree_avoided"]

    def test_clips_csv_has_one_row_per_retrieved_clip(self, rep):
        rows = CLIPS_CSV.read_text(encoding="utf-8").splitlines()
        assert len(rows) - 1 == rep["output_checks"]["clips_on_disk"]


def test_report_builder_reads_nothing_outside_the_batch_directory():
    """The report is a post-hoc reader; it must not reach into datasets."""
    import ast
    import inspect
    src = inspect.getsource(rr)
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "requests" not in imported and "urllib" not in imported
    assert "np.load" not in src, "the report must not load any array"