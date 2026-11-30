"""Experiment 5 Batch 1 landmark extraction: eligibility, isolation, integrity.

The extraction is only meaningful if it processed exactly the audited set, kept
each clip's tracker private, and touched nothing outside its own output tree.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.experiment5 import batch1_extraction_report as ber
from ml_pipeline.training.experiment5 import execution_mode as em
from ml_pipeline.training.experiment5 import extract_batch1 as ex

REPO = Path(__file__).resolve().parents[2]
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LANDMARKS = BATCH / "staging" / "landmarks"
AUDIT = BATCH / "visual_audit" / "visual_audit_findings.json"
REPORT = BATCH / "extraction_report" / "extraction_report.json"
RUN_LOG = BATCH / "audit" / "extraction_run.json"
RETRIEVAL_CSV = BATCH / "retrieval_report" / "retrieval_clips.csv"

RAN = RUN_LOG.is_file() and REPORT.is_file()
needs_run = pytest.mark.skipif(not RAN, reason="no extraction run on disk")
needs_audit = pytest.mark.skipif(not AUDIT.is_file(), reason="audit not present")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Execution mode                                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("argv,expected", [
    ([], False), (["--dry-run"], False), (["--execute"], True),
    (["--execute", "--dry-run"], False), (["--limit", "5"], False),
    (["--execute", "--limit", "5"], True),
])
def test_execute_requires_an_explicit_flag(argv, expected):
    """The defect this guards: `--dry-run` with default=True made every
    authorised run a silent no-op."""
    assert em.resolve_execute(argv)[0] is expected


# --------------------------------------------------------------------------- #
# Eligibility                                                                  #
# --------------------------------------------------------------------------- #
@needs_audit
class TestEligibility:
    def test_selects_exactly_35_unique_records(self):
        elig = ex.select_eligible(ex.load_adapter_manifest())
        assert len(elig) == 35
        assert len({r["id"] for r in elig}) == 35

    def test_class_distribution_is_water_21_who_14(self):
        elig = ex.select_eligible(ex.load_adapter_manifest())
        counts = {}
        for r in elig:
            counts[r["directory"]] = counts.get(r["directory"], 0) + 1
        assert counts == {"WATER": 21, "WHO": 14}

    def test_none_of_the_four_audit_exclusions_is_selected(self):
        elig = {r["id"] for r in ex.select_eligible(ex.load_adapter_manifest())}
        findings = json.loads(AUDIT.read_text(encoding="utf-8"))
        excluded = {c["record_id"] for c in findings["clips"]
                    if c["decision"] != "visually_usable"}
        assert len(excluded) == 4
        assert not (excluded & elig)

    def test_selection_is_driven_only_by_visual_usable(self):
        findings = json.loads(AUDIT.read_text(encoding="utf-8"))
        usable = {c["record_id"] for c in findings["clips"]
                  if c["decision"] == "visually_usable"}
        assert {r["id"] for r in ex.select_eligible(ex.load_adapter_manifest())} \
            == usable

    def test_a_changed_audit_fails_loudly(self, tmp_path):
        """A tampered audit must abort, not quietly change the extract set."""
        findings = json.loads(AUDIT.read_text(encoding="utf-8"))
        for c in findings["clips"]:
            if c["record_id"] == findings["clips"][0]["record_id"]:
                c["decision"] = "uncertain"
        p = tmp_path / "tampered.json"
        p.write_text(json.dumps(findings), encoding="utf-8")
        with pytest.raises(SystemExit):
            ex.select_eligible(ex.load_adapter_manifest(), p)


# --------------------------------------------------------------------------- #
# Array validation                                                             #
# --------------------------------------------------------------------------- #
@needs_run
class TestArrayValidation:
    def test_validates_shape_dtype_and_finiteness(self, tmp_path):
        good = np.random.default_rng(0).normal(
            0.5, 0.05, (30, 21, 3)).astype(np.float32)
        p = tmp_path / "good.npy"
        np.save(p, good)
        v = ex.validate_array(p)
        assert v["ok"] is True
        assert v["shape_ok"] and v["dtype_ok"] and v["finite"]
        assert v["non_degenerate"] is True

    @pytest.mark.parametrize("arr,why", [
        (np.zeros((30, 21, 3), np.float32), "all zero"),
        (np.full((30, 21, 3), 0.5, np.float32), "frozen constant"),
    ])
    def test_rejects_degenerate_content(self, tmp_path, arr, why):
        p = tmp_path / "bad.npy"
        np.save(p, arr)
        v = ex.validate_array(p)
        assert v["ok"] is False, why
        assert "degenerate" in v["reason"]

    def test_rejects_wrong_shape_and_dtype(self, tmp_path):
        rng = np.random.default_rng(1)
        bad_shape = tmp_path / "s.npy"
        rng.normal(0.5, 0.05, (20, 21, 3)).astype(np.float32)
        np.save(bad_shape, rng.normal(0.5, 0.05, (20, 21, 3)))
        assert ex.validate_array(bad_shape)["ok"] is False

        bad_dtype = tmp_path / "d.npy"
        np.save(bad_dtype, rng.normal(0.5, 0.05, (30, 21, 3)))
        assert ex.validate_array(bad_dtype)["dtype_ok"] is False

    def test_rejects_non_finite_values(self, tmp_path):
        arr = np.random.default_rng(2).normal(
            0.5, 0.05, (30, 21, 3)).astype(np.float32)
        arr[0, 0, 0] = np.nan
        p = tmp_path / "nan.npy"
        np.save(p, arr)
        v = ex.validate_array(p)
        assert v["finite"] is False and v["ok"] is False

    def test_reports_a_load_failure_rather_than_raising(self, tmp_path):
        p = tmp_path / "notanarray.npy"
        p.write_bytes(b"garbage")
        v = ex.validate_array(p)
        assert v["ok"] is False and v["loaded"] is False


@needs_run
class TestRunOutcome:
    @pytest.fixture(scope="class")
    def run(self):
        return json.loads(RUN_LOG.read_text(encoding="utf-8"))

    def test_all_35_attempted_and_extracted(self, run):
        assert run["records"] == 35
        assert run["outcomes"] == {"extracted": 35}
        assert run["arrays_written"] == 35

    def test_per_class_counts_are_21_and_14(self, run):
        from collections import Counter
        c = Counter(r["directory"] for r in run["per_clip"])
        assert dict(c) == {"WATER": 21, "WHO": 14}

    def test_nothing_was_fabricated_or_skipped(self, run):
        assert run["fabricated_frames"] == 0
        assert run["dataset_files_written"] == 0
        assert run["model_files_written"] == 0
        assert not [r for r in run["per_clip"]
                    if r["outcome"] in ("failed", "missing_clip", "pending")]

    def test_every_clip_had_well_above_the_minimum_hand_frames(self, run):
        for r in run["per_clip"]:
            assert r["hand_frames"] >= max(5, 30 // 3) == 10, r["id"]

    def test_no_clip_required_frame_duplication(self, run):
        """Every clip had at least 30 hand-frames, so the linspace resampler
        never had to duplicate a frame."""
        assert all(r["hand_frames"] >= 30 for r in run["per_clip"])
        assert not [r for r in run["per_clip"]
                    if r.get("resampled_by_duplication")]

    def test_tracker_isolation_is_evidenced_by_timestamps(self, run):
        rows = run["per_clip"]
        assert all(r["initial_ts_ms"] == 0 for r in rows), \
            "a shared tracker would show a non-zero initial timestamp"
        assert all(r["ts_ms_after"] == r["frames_seen"] * 33 for r in rows), \
            "the timestamp counter must advance exactly once per frame"

    def test_every_tracker_was_closed(self, run):
        assert all(r["tracker_closed"] is True for r in run["per_clip"])

    def test_timing_is_recorded_per_clip(self, run):
        for r in run["per_clip"]:
            for key in ("tracker_init_seconds", "extraction_seconds", "seconds"):
                assert r.get(key) is not None and r[key] >= 0, (r["id"], key)


# --------------------------------------------------------------------------- #
# Report                                                                       #
# --------------------------------------------------------------------------- #
@needs_run
class TestReport:
    @pytest.fixture(scope="class")
    def rep(self):
        return json.loads(REPORT.read_text(encoding="utf-8"))

    def test_report_does_not_claim_usable_training_samples(self, rep):
        v = rep["visually_usable_vs_extracted"]
        assert v["visually_usable_clips"] == 35
        assert v["landmark_sequences_produced"] == 35
        assert v["confirmed_usable_training_samples"] is None
        assert "not a usable training sample" in v["caveat"]

    def test_report_states_the_prohibited_steps_did_not_run(self, rep):
        ran = rep["ran"]
        assert ran["landmark_extraction"] is True
        for k in ("dataset_builders", "training", "evaluation"):
            assert ran[k] is False, k
        assert ran["test_arrays_read"] == 0
        assert ran["dataset_files_written"] == 0
        assert ran["model_files_written"] == 0

    def test_all_35_arrays_validated_ok(self, rep):
        v = rep["output_validation"]
        assert v["arrays_checked"] == 35
        assert v["all_ok"] == 35
        assert v["failures"] == []
        assert v["distinct_array_hashes"] == 35, "arrays must be distinct"

    def test_isolation_verdict_is_isolated(self, rep):
        ti = rep["tracker_isolation"]
        assert ti["verdict"] == "isolated"
        assert ti["all_started_at_zero_ts"] is True
        assert ti["timestamp_advanced_33ms_per_frame"] is True
        assert ti["all_trackers_closed"] is True

    def test_id_based_metric_is_distrusted_explicitly(self, rep):
        ti = rep["tracker_isolation"]
        assert ti["id_metric_trusted"] is False
        assert "CPython" in ti["id_metric_note"]

    def test_source_clip_hashes_unchanged_after_extraction(self, rep):
        si = rep["source_clip_integrity"]
        assert si["clips_checked"] == 39
        assert si["drifted"] == []
        assert si["verified_after_extraction"] is True

    def test_arrays_are_confined_to_the_landmark_output_root(self, rep):
        root = rep["confinement"]["output_root"]
        assert rep["confinement"]["arrays_outside_output_root"] == []
        assert root.endswith("staging/landmarks")
        assert rep["confinement"]["overwrites"] == 0

    def test_eligibility_block_records_the_exclusions(self, rep):
        e = rep["eligibility"]
        assert e["selected"] == 35
        assert e["actual_class_distribution"] == {"WATER": 21, "WHO": 14}
        assert len(e["excluded_by_audit"]) == 4
        assert e["excluded_none_selected"] is True
        assert e["audit_decisions_unmodified"] is True

    def test_runtime_reports_tracker_init_overhead(self, rep):
        r = rep["runtime_seconds"]
        assert r["tracker_init_total"] > 0
        assert r["extraction_total"] > 0
        assert r["per_clip_total"] >= r["tracker_init_total"]
        assert "reloaded for every clip" in r["note"]


@needs_run
class TestConfinementAndIntegrity:
    def test_exactly_35_arrays_on_disk(self):
        assert len(list(LANDMARKS.rglob("*.npy"))) == 35

    def test_no_array_landed_in_a_dataset_or_official_model_tree(self):
        for root in (REPO / "ml_pipeline" / "datasets",
                     REPO / "ml_pipeline" / "models" / "exp_100",
                     REPO / "ml_pipeline" / "models" / "exp_100_trajectory",
                     REPO / "ml_pipeline" / "models" / "final100"):
            stray = [p for p in root.rglob("*.npy")
                     if p.stat().st_mtime_ns > (RUN_LOG.stat().st_mtime_ns
                                                - 3600 * 10**9)
                     and p.resolve().is_relative_to(BATCH.resolve()) is False]
            assert stray == [], [str(p) for p in stray]

    def test_approved_plan_and_audit_findings_are_untouched(self):
        recorded = json.loads(
            (BATCH / "audit" / "plan_hashes.json").read_text(encoding="utf-8"))
        for name, rec in recorded["artifacts"].items():
            assert sha256_file(BATCH / name) == rec["sha256"], name

    def test_audit_decisions_still_read_three_uncertain_one_rejected(self):
        f = json.loads(AUDIT.read_text(encoding="utf-8"))
        assert f["counts"]["uncertain"] == 3
        assert f["counts"]["visually_rejected"] == 1
        assert f["counts"]["visually_usable"] == 35

    def test_no_excluded_clip_has_an_array(self):
        f = json.loads(AUDIT.read_text(encoding="utf-8"))
        excluded = [c for c in f["clips"] if c["decision"] != "visually_usable"]
        assert len(excluded) == 4
        for c in excluded:
            matches = list(LANDMARKS.rglob(f"{c['record_id']}.npy"))
            assert matches == [], f"{c['record_id']} was extracted despite exclusion"

    def test_report_builder_opens_no_dataset_tree(self):
        import ast
        import inspect
        src = inspect.getsource(ber)
        assert "ml_pipeline\" / \"datasets" not in src
        tree = ast.parse(src)
        # np.load is allowed only for arrays this run wrote
        loads = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "load"]
        assert loads, "the report must re-validate the written arrays"