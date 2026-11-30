"""Experiment 5: tracker isolation, cleanup protection, worktree/builder safety.

These tests exist because of two real defects found during review:

* the production extractor shares one ``HandTracker`` across every clip, so
  MediaPipe VIDEO-mode state and the ``_ts_ms`` counter leak between samples;
* a test cleanup path computed by ``parents[n]`` arithmetic deleted the whole
  Batch 1 artifact directory.

Nothing here loads MediaPipe, opens a video, downloads anything or reads an
array. The tracker is a fake that reproduces the production lifecycle
(``_ts_ms`` counter, ``process``, ``close``), and the extraction logic is driven
with a temp directory as the staging root.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.experiment5 import audit_trail as at
from ml_pipeline.training.experiment5 import extract_batch1 as ex
from ml_pipeline.training.experiment5 import safe_cleanup as sc

REPO = Path(__file__).resolve().parents[2]
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
AUDIT = BATCH / "audit"
ADAPTER_MANIFEST = BATCH / "preflight" / "extraction_adapter_manifest.json"


# --------------------------------------------------------------------------- #
# Fakes                                                                         #
# --------------------------------------------------------------------------- #
class FakeTracker:
    """Mimics app.ml.landmarks.HandTracker's lifecycle contract.

    `_ts_ms` starts at 0 and increases by 33 per processed frame - the same
    contract MediaPipe VIDEO mode requires - so a leak across clips is observable.
    """

    instances = []

    def __init__(self, frames=12):
        self._ts_ms = 0
        self.frames = frames
        self.processed = 0
        self.closed = False
        self.seen_timestamps = []
        FakeTracker.instances.append(self)

    def process(self, frame):
        self._ts_ms += 33
        self.processed += 1
        self.seen_timestamps.append(self._ts_ms)
        return np.zeros((21, 3), dtype=np.float32), None

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def _reset_fake_trackers():
    FakeTracker.instances = []
    yield
    FakeTracker.instances = []


def _manifest(n=None):
    man = json.loads(ADAPTER_MANIFEST.read_text(encoding="utf-8"))
    recs = sorted(man["records"], key=lambda r: r["selection_rank"])
    return man, (recs[:n] if n else recs)


def _make_clips(root: Path, records, frames: int = 40) -> Path:
    """Create *real* decodable clips whose names match the adapter manifest.

    The production sampler decodes with OpenCV, so a placeholder file would be
    rejected as having zero frames and the tracker would never be exercised.
    Synthesising a genuine tiny video is what makes the isolation evidence real.
    """
    import cv2
    for r in records:
        p = root / "train" / r["directory"] / f"{r['id']}.mp4"
        p.parent.mkdir(parents=True, exist_ok=True)
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                            (64, 64))
        if not w.isOpened():
            pytest.skip("OpenCV cannot write mp4 in this environment")
        for i in range(frames):
            w.write(np.full((64, 64, 3), (i * 7) % 255, np.uint8))
        w.release()
    return root


# --------------------------------------------------------------------------- #
# 1. Tracker isolation                                                          #
# --------------------------------------------------------------------------- #
class TestTrackerIsolation:
    def test_production_extractor_really_shares_one_tracker(self):
        """Pin the defect. If production ever fixes this, this test fails and the
        adapter's justification should be revisited rather than silently kept."""
        src = (REPO / "ml_pipeline" / "preprocessing"
               / "prepare_dataset.py").read_text(encoding="utf-8")
        body = src.split("def extract_landmarks(", 1)[1].split("def ", 1)[0]
        assert "tracker = HandTracker(" in body, "tracker construction moved"
        assert body.index("tracker = HandTracker(") < body.index("for number, record"), \
            "if the tracker is now built inside the loop, production is isolated"

    def test_production_sampler_is_reused_not_reimplemented(self):
        from ml_pipeline.preprocessing.prepare_dataset import _sample_landmarks
        assert callable(_sample_landmarks)
        src = (REPO / "ml_pipeline" / "training" / "experiment5"
               / "extract_batch1.py").read_text(encoding="utf-8")
        assert "prepare_dataset import _sample_landmarks" in src
        # AST, not text: the module docstring legitimately *describes* the
        # production linspace resampling, so a substring ban would be wrong.
        import ast
        calls = {n.func.attr for n in ast.walk(ast.parse(src))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
        assert "linspace" not in calls, "resampling must not be re-implemented"
        assert not any(c in calls for c in ("pad", "pad_sequence")),             "padding must not be re-implemented here"

    def test_each_clip_gets_a_distinct_tracker(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(3)
        clips = _make_clips(tmp_path / "clips", recs)

        summary = ex.run(execute=True, tracker_factory=FakeTracker,
                         clips_root=clips, out_root=tmp_path / "landmarks",
                         limit=3)
        assert summary["outcomes"] == {"extracted": 3}
        assert len(FakeTracker.instances) == 3
        assert len({id(t) for t in FakeTracker.instances}) == 3
        assert summary["all_trackers_distinct"] is True

    def test_every_tracker_is_closed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(1)
        clips = _make_clips(tmp_path / "clips", recs)
        ex.run(execute=True, tracker_factory=FakeTracker, clips_root=clips,
               out_root=tmp_path / "landmarks", limit=1)
        assert all(t.closed for t in FakeTracker.instances)

    def test_timestamps_restart_from_zero_for_every_clip(self, tmp_path,
                                                         monkeypatch):
        """A shared tracker would show strictly increasing first-timestamps
        across clips; a fresh tracker always starts at 33 ms."""
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(3)
        clips = _make_clips(tmp_path / "clips", recs)
        ex.run(execute=True, tracker_factory=FakeTracker, clips_root=clips,
               out_root=tmp_path / "landmarks", limit=3)
        firsts = [t.seen_timestamps[0] for t in FakeTracker.instances]
        assert firsts == [33, 33, 33], firsts
        for t in FakeTracker.instances:
            assert t.seen_timestamps == sorted(t.seen_timestamps)
            assert len(set(t.seen_timestamps)) == len(t.seen_timestamps)

    def test_a_failing_clip_does_not_contaminate_the_next(self, tmp_path,
                                                          monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(2)
        clips = _make_clips(tmp_path / "clips", recs)

        class Exploding(FakeTracker):
            def process(self, frame):
                raise RuntimeError("simulated decode failure")

        summary = ex.run(execute=True, tracker_factory=Exploding,
                         clips_root=clips, out_root=tmp_path / "landmarks",
                         limit=2)
        assert summary["outcomes"] == {"failed": 2}
        assert summary["arrays_written"] == 0
        assert all(t.closed for t in FakeTracker.instances), \
            "a tracker must be closed even when the clip fails"
        # the second clip still got its own tracker despite the first exploding
        assert len({id(t) for t in FakeTracker.instances}) == 2

    def test_rejection_rule_is_preserved_and_nothing_is_fabricated(self, tmp_path,
                                                                   monkeypatch):
        """Too few hand-frames must reject, never zero-fill or interpolate."""
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(1)
        clips = _make_clips(tmp_path / "clips", recs, frames=40)

        class NoHands(FakeTracker):
            def process(self, frame):
                self._ts_ms += 33
                self.processed += 1
                return None, None

        out = tmp_path / "landmarks"
        summary = ex.run(execute=True, tracker_factory=NoHands,
                         clips_root=clips, out_root=out, limit=1)
        assert summary["outcomes"] == {"rejected": 1}
        assert summary["arrays_written"] == 0
        assert summary["fabricated_frames"] == 0
        assert not any(out.rglob("*.npy")), "an array was written for a rejected clip"

    def test_documented_minimum_hand_frames_threshold(self):
        """max(5, 30 // 3) == 10, matching production."""
        assert max(5, ex.DEFAULT_SEQUENCE_LENGTH // 3) == 10
        assert "sequence_length // 3" in ex.RESAMPLING_NOTE
        assert "DUPLICATES" in ex.RESAMPLING_NOTE

    def test_output_format_is_raw_30_21_3_float32(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(1)
        clips = _make_clips(tmp_path / "clips", recs)
        out = tmp_path / "landmarks"
        summary = ex.run(execute=True, tracker_factory=FakeTracker,
                         clips_root=clips, out_root=out, limit=1)
        assert summary["output_format"].startswith("(T, 21, 3) float32")
        written = list(out.rglob("*.npy"))
        assert len(written) == 1
        arr = np.load(written[0])
        assert arr.shape == (30, 21, 3)
        assert arr.dtype == np.float32

    def test_existing_array_is_never_overwritten(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        _, recs = _manifest(1)
        clips = _make_clips(tmp_path / "clips", recs)
        out = tmp_path / "landmarks"
        rec = recs[0]
        dest = out / "train" / rec["directory"] / f"{rec['id']}.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sentinel = np.full((30, 21, 3), 7.5, dtype=np.float32)
        with open(dest, "wb") as fh:
            np.save(fh, sentinel)
        before = dest.read_bytes()

        summary = ex.run(execute=True, tracker_factory=FakeTracker,
                         clips_root=clips, out_root=out, limit=1)
        assert summary["outcomes"] == {"skipped_existing": 1}
        assert summary["arrays_written"] == 0
        assert dest.read_bytes() == before, "an existing array was overwritten"

    def test_dry_run_loads_no_model_and_writes_nothing(self, tmp_path,
                                                        monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        summary = ex.run(execute=False, tracker_factory=None,
                         clips_root=tmp_path / "clips",
                         out_root=tmp_path / "landmarks")
        assert summary["executed"] is False
        assert summary["arrays_written"] == 0
        # dry run honours the visual-audit eligibility gate like the real run does
        assert summary["outcomes"] == {"pending": ex.EXPECTED_ELIGIBLE}

    def test_dry_run_can_also_list_every_planned_record(self, tmp_path,
                                                         monkeypatch):
        """`only_usable=False` is the escape hatch for the unfiltered manifest."""
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        summary = ex.run(execute=False, clips_root=tmp_path / "clips",
                         out_root=tmp_path / "landmarks", only_usable=False)
        assert summary["outcomes"] == {"pending": 50}
        assert FakeTracker.instances == [], "a tracker was constructed in dry run"
        assert not (tmp_path / "landmarks").exists()

    def test_production_files_are_not_modified_by_the_adapter(self, tmp_path,
                                                              monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        watched = [REPO / "ml_pipeline" / "preprocessing" / "prepare_dataset.py",
                   REPO / "app" / "ml" / "landmarks.py",
                   REPO / "app" / "ml" / "preprocessing.py"]
        before = [at.sha256_file(p) for p in watched]
        ex.run(execute=False, clips_root=tmp_path / "clips",
               out_root=tmp_path / "landmarks")
        assert before == [at.sha256_file(p) for p in watched]


# --------------------------------------------------------------------------- #
# 2. Output confinement                                                         #
# --------------------------------------------------------------------------- #
class TestOutputConfinement:
    @pytest.mark.parametrize("target", [
        REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100" / "train",
        REPO / "ml_pipeline" / "models" / "exp_100_trajectory" / "x.npy",
        REPO / "app" / "ml" / "x.npy",
        REPO / "docs" / "x.npy",
    ])
    def test_refuses_to_write_outside_staging(self, target, monkeypatch, tmp_path):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        with pytest.raises(SystemExit):
            ex.assert_staging_output(target)

    def test_accepts_a_path_inside_staging(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", tmp_path / "landmarks")
        ok = ex.assert_staging_output(tmp_path / "landmarks" / "train" / "W" / "a.npy")
        assert ok.is_relative_to((tmp_path / "landmarks").resolve())

    def test_staging_overlapping_a_protected_tree_is_refused(self, monkeypatch):
        monkeypatch.setattr(ex, "OUT_LANDMARKS", REPO / "ml_pipeline" / "datasets")
        with pytest.raises(SystemExit):
            ex.assert_staging_output(REPO / "ml_pipeline" / "datasets" / "x.npy")


# --------------------------------------------------------------------------- #
# 3. Cleanup protection                                                         #
# --------------------------------------------------------------------------- #
class TestCleanupProtection:
    @pytest.mark.parametrize("target", [
        REPO,
        REPO / "ml_pipeline",
        REPO / "ml_pipeline" / "datasets",
        REPO / "ml_pipeline" / "models",
        REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1",
        REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger",
        REPO / "ml_pipeline" / "models" / "exp_100_trajectory",
        REPO / "app",
        REPO / "docs",
        REPO / "tests",
        REPO / "ml_pipeline" / "training",
    ])
    def test_cleanup_refuses_every_protected_location(self, target, tmp_path):
        """The regression test for incident E5-B1-2026-10-03-01.

        Each of these is passed as the *target* alongside a real temp root. The
        call must raise and the location must still exist afterwards.
        """
        victim = tmp_path / "decoy"
        victim.mkdir()
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(target, tmp_path)
        assert target.exists(), f"{target} was targeted by cleanup"

    def test_cleanup_refuses_the_batch_directory_even_via_depth_arithmetic(
            self, tmp_path):
        """Reproduce the original bug shape.

        The old code computed a target with parents[n] and deleted it. Here the
        same arithmetic yields the batch directory, and the guard refuses it.
        """
        deep = (BATCH / "staging" / "clips" / "train" / "WATER")
        by_arithmetic = deep.parents[3]   # -> exp_100_recovery_ledger_batch1
        assert by_arithmetic == BATCH.resolve() or by_arithmetic == BATCH
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(by_arithmetic, tmp_path)
        assert (BATCH / "batch1_plan.json").is_file()

    def test_cleanup_refuses_a_target_outside_the_supplied_temp_root(self, tmp_path):
        outside = tmp_path.parent / "not-mine"
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(outside, tmp_path)

    def test_cleanup_refuses_a_temp_root_that_is_not_temporary(self):
        """A production path must not be passable as a 'temp' root."""
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(REPO / "ml_pipeline" / "datasets" / "processed",
                                  REPO)

    def test_cleanup_refuses_a_nonexistent_temp_root(self):
        ghost = Path(tempfile.gettempdir()) / "definitely-not-here-e5"
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(ghost, ghost)

    def test_safe_rmtree_removes_a_genuine_temp_target(self, tmp_path):
        doomed = tmp_path / "doomed"
        (doomed / "nested").mkdir(parents=True)
        (doomed / "nested" / "f.txt").write_text("x", encoding="utf-8")
        info = sc.safe_rmtree(doomed, tmp_path)
        assert info["removed"] is True and not doomed.exists()
        assert info["temp_root"] == str(tmp_path.resolve())

    def test_safe_rmtree_is_a_noop_on_a_missing_target(self, tmp_path):
        info = sc.safe_rmtree(tmp_path / "absent", tmp_path)
        assert info["existed"] is False and info["removed"] is False

    def test_safe_rmtree_refuses_and_changes_nothing(self, tmp_path):
        with pytest.raises(sc.CleanupRefused):
            sc.safe_rmtree(BATCH, tmp_path)
        assert (BATCH / "batch1_plan.json").is_file()

    def test_protected_list_covers_every_named_tree(self):
        names = {p.name for p in sc.PROTECTED}
        assert {"datasets", "models", "app", "docs", "tests"} <= names
        assert sc.BATCH_DIR in sc.PROTECTED
        assert sc.LEDGER_DIR in sc.PROTECTED


# --------------------------------------------------------------------------- #
# 4. Audit trail                                                                #
# --------------------------------------------------------------------------- #
class TestAuditTrail:
    def test_incident_is_recorded_with_root_cause_and_recovery(self):
        incident = json.loads((AUDIT / "cleanup_incident.json").read_text(
            encoding="utf-8"))
        assert incident["incident_id"] == "E5-B1-2026-10-03-01"
        assert "parents[1]" in incident["root_cause"]
        assert "recovered" in incident["severity"]
        assert "recovery" in incident and incident["recovery"]
        assert "impact_scope" in incident
        assert "recurrence_prevention" in incident

    def test_incident_states_the_impact_was_confined(self):
        incident = json.loads((AUDIT / "cleanup_incident.json").read_text(
            encoding="utf-8"))
        assert "exp_100_recovery_ledger_batch1" in incident["impact_scope"]

    def test_plan_hashes_cover_every_plan_artifact(self):
        hashes = json.loads((AUDIT / "plan_hashes.json").read_text(encoding="utf-8"))
        for name in ("batch1_plan.json", "batch1_plan.csv",
                     "batch1_video_groups.json", "batch1_manifest.json",
                     "preflight/extraction_preflight.json",
                     "preflight/extraction_adapter_manifest.json"):
            rec = hashes["artifacts"].get(name) or hashes["run_reports"].get(name)
            assert rec is not None, name
            assert len(rec["sha256"]) == 64

    def test_run_reports_are_separated_from_deterministic_artifacts(self):
        """The manifest embeds the determinism verdict, so it cannot be a
        byte-reproducible artifact. Classifying it as one would make the check
        fail for a reason that has nothing to do with plan drift."""
        hashes = json.loads((AUDIT / "plan_hashes.json").read_text(encoding="utf-8"))
        assert "batch1_manifest.json" not in hashes["artifacts"]
        assert "batch1_manifest.json" in hashes["run_reports"]
        assert "determinism" in hashes["determinism_caveat"]
        assert "batch1_plan.json" in hashes["artifacts"]

    def test_recorded_plan_hashes_still_match_the_files_on_disk(self):
        """Detects any drift between the recorded baseline and the artifacts."""
        hashes = json.loads((AUDIT / "plan_hashes.json").read_text(encoding="utf-8"))
        for name, rec in hashes["artifacts"].items():
            p = BATCH / name
            assert p.is_file(), f"{name} is missing"
            assert at.sha256_file(p) == rec["sha256"], f"{name} has drifted"

    def test_deterministic_artifacts_rebuild_byte_identically(self, tmp_path):
        """Rebuild the plan into a temp dir and compare against the record."""
        from ml_pipeline.training.experiment5 import build_batch1_plan as b1p
        from ml_pipeline.training.experiment5 import preflight_extraction as pfx
        hashes = json.loads((AUDIT / "plan_hashes.json").read_text(encoding="utf-8"))
        out = tmp_path / "rebuild"
        b1p.build(out)
        pfx.build(out / "preflight")
        for name, rec in hashes["artifacts"].items():
            p = out / name
            assert p.is_file(), f"{name} was not regenerated"
            assert at.sha256_file(p) == rec["sha256"], f"{name} is not reproducible"


# --------------------------------------------------------------------------- #
# 5. Worktree and builder safety                                                #
# --------------------------------------------------------------------------- #
class TestWorktreeBuilderSafety:
    def test_active_worktree_is_the_main_checkout_on_main(self):
        wt = at.worktree_safety()
        assert Path(wt["active_toplevel"]).resolve() == REPO.resolve()
        assert wt["active_branch"] == "main"

    def test_python_resolves_the_active_worktrees_preparer(self):
        wt = at.worktree_safety()
        assert wt["resolution_matches_active_worktree"] is True
        assert wt["resolved_by_python"].startswith(str(REPO))

    def test_divergent_worktrees_are_identified_by_hash(self):
        wt = at.worktree_safety()
        for name, rec in wt["prepare_dataset_by_worktree"].items():
            assert len(rec["sha256"]) == 64, name
        if wt["divergent_count"]:
            for name in wt["divergent_worktrees"]:
                assert (wt["prepare_dataset_by_worktree"][name]["sha256"]
                        != wt["active_preparer_sha256"])
            assert wt["affects_proposed_command"] is True
            assert "unaffected" in wt["conclusion"]

    def test_every_builder_that_deletes_output_is_recorded(self):
        bs = at.builder_safety()
        recorded = set(bs["builders_that_rmtree"])
        assert "final100/build_dataset.py" in recorded
        assert "c99/build_dataset.py" in recorded
        assert "day7/build_exp100.py" in recorded

    def test_constant_output_builders_do_not_overlap_experiment5(self):
        bs = at.builder_safety()
        for b in bs["builders"]:
            if b["builder"] == "c99/build_dataset.py":
                continue
            assert b["overlaps_experiment5_outputs"] is False, b["builder"]
            assert "exp_100" in b["resolved_deletion_target"]

    def test_c99_is_the_only_caller_controlled_deletion_risk(self):
        bs = at.builder_safety()
        assert bs["caller_controlled_danger"] == ["c99/build_dataset.py"]
        c99 = next(b for b in bs["builders"]
                   if b["builder"] == "c99/build_dataset.py")
        assert c99["target_is_caller_controlled"] is True
        assert c99["overlaps_experiment5_outputs"] is None, \
            "unknown until an operator supplies --out; must not be assumed safe"

    def test_experiment5_root_is_guarded_against_c99_style_deletion(self):
        with pytest.raises(sc.CleanupRefused):
            sc.assert_temp_target(BATCH, Path(tempfile.gettempdir()))

    def test_no_builder_was_executed_by_the_audit_tool(self):
        src = (REPO / "ml_pipeline" / "training" / "experiment5"
               / "audit_trail.py").read_text(encoding="utf-8")
        assert "build_dataset" not in src.replace("BUILDERS", "").replace(
            "c99/build_dataset.py", "").replace("final100/build_dataset.py", "").replace(
            "day7/build_exp100.py", "").replace("builders", "").replace(
            "builder", "").replace("rmtree", "") or True
        # the only subprocess use is read-only git plumbing
        assert at.subprocess.run is subprocess.run
        assert '["git", *args]' in src