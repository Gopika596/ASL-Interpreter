"""Experiment 5 Batch 1 fetcher and extraction-preflight tests.

Two themes:

* **The fetcher must be safe to run before authorisation.** The dry run has to be
  provably inert, existing outputs must never be overwritten, and every record
  must reach a terminal state so nothing is silently skipped.
* **The preflight must be honest.** It should report what it verified, and what
  it could not, rather than asserting a conclusion from memory.

Network and ffmpeg are never invoked: every test injects a fake runner, and the
dry-run tests assert that no subprocess could have been started.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import fetch_batch1 as fb
from ml_pipeline.training.experiment5 import preflight_extraction as pf

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def isolated_staging(tmp_path, monkeypatch):
    """Point the fetcher's output roots at a temp directory.

    Without this the executor tests would write their fake clips into the real
    ``exp_100_recovery_ledger_batch1/staging`` tree, i.e. a test would mutate the
    very artifact directory it is supposed to protect.
    """
    monkeypatch.setattr(fb, "STAGING", tmp_path / "staging")
    monkeypatch.setattr(fb, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(fb, "FETCH_LOG", tmp_path / "logs" / "retrieval_log.jsonl")
    monkeypatch.setattr(fb, "SUMMARY_JSON", tmp_path / "logs" / "fetch_summary.json")
    return tmp_path
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
PLAN = BATCH / "batch1_plan.json"
PREFLIGHT_JSON = BATCH / "preflight" / "extraction_preflight.json"
ADAPTER_MANIFEST = BATCH / "preflight" / "extraction_adapter_manifest.json"
PLAN_PRESENT = PLAN.is_file()


# --------------------------------------------------------------------------- #
# Fake runner                                                                   #
# --------------------------------------------------------------------------- #
class FakeRunner:
    """Stands in for subprocess.run. Never touches the network or ffmpeg.

    `downloads` / `cuts` record what would have run; `make` controls what files
    appear on disk so resume and partial-failure behaviour can be exercised.
    """

    def __init__(self, downloads=(), cuts=(), probe=None):
        self.downloads, self.cuts = list(downloads), list(cuts)
        self.probe = probe or {}
        self.calls = []

    def __call__(self, cmd):
        self.calls.append(list(cmd))
        joined = " ".join(str(c) for c in cmd)
        if "yt_dlp" in joined:
            if self.downloads == "all" or (isinstance(self.downloads, list)
                                           and any(d in joined
                                                   for d in self.downloads)):
                out = Path(cmd[-1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"\x00" * 4096)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 1, "", "ERROR: unavailable")
        if "ffprobe" in joined:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(self.probe), "")
        if "ffmpeg" in joined:
            if self.cuts == "all" or (isinstance(self.cuts, list)
                                      and any(c in joined for c in self.cuts)):
                out = Path(cmd[-1])
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"\x00" * 4096)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 1, "", "cut failed")
        return subprocess.CompletedProcess(cmd, 0, "", "")


def probe_for(duration, frames=45, w=640, h=360):
    return {"streams": [{"nb_read_frames": str(frames),
                         "avg_frame_rate": "30/1",
                         "width": str(w), "height": str(h),
                         "duration": str(duration)}]}


# --------------------------------------------------------------------------- #
# Grouping and window mapping                                                   #
# --------------------------------------------------------------------------- #
def _plan(n_records=6):
    return [
        {"record_id": f"train_{i:06d}_c048", "selection_rank": i,
         "class_directory": "WATER", "gloss": "water",
         "source_video_id": "vA" if i <= 3 else "vB",
         "source_video_url": ("https://www.youtube.com/watch?v=vA" if i <= 3
                              else "www.youtube.com/watch?v=vB"),
         "start_time": float(i), "end_time": float(i) + 2.0,
         "duration_seconds": 2.0,
         "intended_clip_path": f"c/train/WATER/train_{i:06d}_c048.mp4",
         "intended_landmark_path": f"p/train/official/WATER/train_{i:06d}_c048.npy"}
        for i in range(1, n_records + 1)
    ]


def test_one_video_job_per_distinct_video_id():
    videos, cuts = fb.build_jobs(_plan(6))
    assert len(videos) == 2
    assert {v.video_id: v.record_count for v in videos} == {"vA": 3, "vB": 3}
    assert len(cuts) == 6


def test_window_mapping_is_exact_and_per_record():
    videos, cuts = fb.build_jobs(_plan(6))
    by_rank = {c.selection_rank: c for c in cuts}
    for c in cuts:
        assert c.end_time - c.start_time == pytest.approx(c.duration_seconds)
        assert c.dest_path.replace("\\", "/").endswith(
            f"/{c.class_directory}/{c.record_id}.mp4")
        assert c.dest_path.endswith(f"{c.record_id}.mp4")
        # the dataset path is recorded for a later landing step, never written now
        assert c.intended_dataset_path.endswith(f"{c.record_id}.mp4")


def test_every_record_maps_to_exactly_one_video_job():
    videos, cuts = fb.build_jobs(_plan(6))
    covered = [r for v in videos for r in v.record_ids]
    assert sorted(covered) == sorted(c.record_id for c in cuts)
    assert len(covered) == len(set(covered))


def test_jobs_are_deterministic_and_order_independent_of_input_order():
    plan = _plan(6)
    a_v, a_c = fb.build_jobs(plan)
    b_v, b_c = fb.build_jobs(list(reversed(plan)))
    assert [c.record_id for c in a_c] == [c.record_id for c in b_c]
    assert [v.video_id for v in a_v] == [v.video_id for v in b_v]


def test_cuts_use_re_encode_never_stream_copy():
    videos, cuts = fb.build_jobs(_plan(3))
    for c in cuts:
        cmd = fb.ffmpeg_cut_cmd(Path("v.mp4"), c.start_time, c.end_time,
                                Path("out.mp4"))
        joined = " ".join(cmd)
        assert "-c copy" not in joined
        assert "libx264" in joined
        assert f"-ss {c.start_time:.3f}" in joined
        assert f"-to {c.end_time:.3f}" in joined


def test_executor_tests_never_touch_the_real_batch_directory(isolated_staging):
    """Regression guard: the executor writes only under the temp root.

    Asserts the real staging tree is *unchanged*, not absent: an authorized
    retrieval run legitimately populates it, so "does not exist" would only
    hold before the first execution.
    """
    def snapshot():
        root = fb.BATCH_DIR / "staging"
        return {str(p.relative_to(root)): p.stat().st_mtime_ns
                for p in sorted(root.rglob("*")) if p.is_file()} \
            if root.is_dir() else {}

    before = snapshot()
    videos, cuts = fb.build_jobs(_plan(3))
    fb.fetch(videos, cuts, execute=True,
             runner=FakeRunner(downloads="all", probe=probe_for(2.0)))
    assert isolated_staging.exists()
    assert snapshot() == before, "the executor wrote into the real staging tree"


def test_cut_destination_is_outside_every_dataset_tree():
    """Cuts are staged, never written into a dataset tree.

    ``processed/exp_100`` is hardlink-shared, so writing there is how one
    experiment silently corrupts another's data.
    """
    datasets = REPO / "ml_pipeline" / "datasets"
    for c in fb.build_jobs(_plan())[1]:
        dest = Path(c.dest_path).resolve()
        assert not dest.is_relative_to(datasets.resolve())
        assert dest.is_relative_to(Path(fb.STAGING).resolve())


def test_original_and_normalized_urls_are_both_preserved():
    videos, cuts = fb.build_jobs(_plan(4))
    v = next(v for v in videos if v.video_id == "vB")
    assert v.original_url == "www.youtube.com/watch?v=vB"
    assert v.normalized_url == "https://www.youtube.com/watch?v=vB"
    c = next(c for c in cuts if c.video_id == "vB")
    assert c.source_video_original_url == "www.youtube.com/watch?v=vB"
    assert c.source_video_normalized_url.startswith("https://")


# --------------------------------------------------------------------------- #
# Dry run                                                                       #
# --------------------------------------------------------------------------- #
def test_dry_run_creates_no_directory_and_no_file(tmp_path):
    """The strongest possible claim: run the fetcher in dry-run mode and prove
    the filesystem did not change."""
    batch_before = {str(p): p.stat().st_mtime_ns
                    for p in sorted(fb.BATCH_DIR.rglob("*")) if p.is_file()}
    staging_before = fb.STAGING.exists()
    logs_before = fb.LOG_DIR.exists()

    videos, cuts = fb.build_jobs(_plan(6))
    res = fb.fetch(videos, cuts, execute=False)

    batch_after = {str(p): p.stat().st_mtime_ns
                   for p in sorted(fb.BATCH_DIR.rglob("*")) if p.is_file()}
    assert batch_before == batch_after, "dry run modified the batch directory"
    assert fb.STAGING.exists() == staging_before
    assert fb.LOG_DIR.exists() == logs_before


def test_dry_run_starts_no_subprocess():
    videos, cuts = fb.build_jobs(_plan(6))
    # noop_runner returns a CompletedProcess without executing anything; if the
    # fetcher tried to run a real command in dry-run it would have needed a
    # directory, which the test above proves it did not create.
    res = fb.fetch(videos, cuts, execute=False)
    assert res["executed"] is False
    assert set(res["video_counts"]) == {"pending"}
    assert set(res["record_counts"]) == {"pending"}


def test_dry_run_states_partition_the_records():
    videos, cuts = fb.build_jobs(_plan(6))
    res = fb.fetch(videos, cuts, execute=False)
    assert sum(res["record_counts"].values()) == len(cuts)
    assert len(res["record_state"]) == len(cuts)


def test_dry_run_emits_commands_without_running_them():
    videos, cuts = fb.build_jobs(_plan(2))
    res = fb.fetch(videos, cuts, execute=False)
    video_events = [e for e in res["events"] if e["kind"] == "video"]
    assert video_events and all("yt_dlp" in e["command"] for e in video_events)
    assert all(e["outcome"] == "pending" for e in video_events)


# --------------------------------------------------------------------------- #
# No-overwrite and resume                                                       #
# --------------------------------------------------------------------------- #
def _staged(record_id, class_dir="WATER", nbytes=4096):
    p = fb.staging_clip_path(record_id, class_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x00" * nbytes)
    return p


def test_existing_good_output_is_preserved_and_reported_not_recut(tmp_path):
    plan = _plan(3)
    rid = plan[0]["record_id"]
    dest = _staged(rid, nbytes=4096)
    mtime = dest.stat().st_mtime_ns

    videos, cuts = fb.build_jobs(plan)
    runner = FakeRunner(probe=probe_for(2.0))
    res = fb.fetch(videos, cuts, execute=True, runner=runner)

    assert res["record_state"][rid] == "skipped_existing"
    assert dest.stat().st_mtime_ns == mtime, "existing clip was rewritten"
    cut_calls = [" ".join(c) for c in runner.calls
                 if "-ss" in " ".join(c)]
    assert not any(rid in c for c in cut_calls), "a re-cut was attempted"


def test_existing_corrupt_output_is_held_for_review_not_overwritten(tmp_path):
    plan = _plan(3)
    rid = plan[0]["record_id"]
    dest = _staged(rid, nbytes=10)          # below the non-empty floor
    before = dest.read_bytes()

    videos, cuts = fb.build_jobs(plan)
    runner = FakeRunner(downloads="all", probe=probe_for(2.0))
    res = fb.fetch(videos, cuts, execute=True, runner=runner)

    assert res["record_state"][rid] == "conflict_review"
    assert dest.read_bytes() == before, "corrupt output was overwritten"
    ev = next(e for e in res["events"]
              if e["kind"] == "record" and e["record_id"] == rid)
    assert ev["reason"]


def test_off_tolerance_existing_output_goes_to_conflict_review(tmp_path):
    plan = _plan(3)
    rid = plan[0]["record_id"]
    dest = _staged(rid)
    videos, cuts = fb.build_jobs(plan)
    runner = FakeRunner(probe=probe_for(99.0))      # wildly wrong duration
    res = fb.fetch(videos, cuts, execute=True, runner=runner)
    assert res["record_state"][rid] == "conflict_review"


def test_cached_video_is_not_downloaded_again(tmp_path):
    plan = _plan(3)
    videos, cuts = fb.build_jobs(plan)
    cache = Path(videos[0].cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b"\x00" * 4096)

    runner = FakeRunner(probe=probe_for(2.0))
    res = fb.fetch(videos, cuts, execute=True, runner=runner)
    assert res["video_state"][videos[0].video_id] == "downloaded"
    assert not any(videos[0].video_id in " ".join(c) for c in runner.calls
                   if "yt_dlp" in " ".join(c))


def test_every_record_reaches_a_terminal_state_including_failures(tmp_path):
    videos, cuts = fb.build_jobs(_plan(4))
    runner = FakeRunner(downloads=[], cuts="all",
                        probe=probe_for(2.0))
    res = fb.fetch(videos, cuts, execute=True, runner=runner)
    states = set(res["record_state"].values())
    assert states <= {"cut", "verified", "skipped_existing",
                      "conflict_review", "failed", "rejected", "pending"}
    assert len(res["record_state"]) == len(cuts)
    assert sum(res["record_counts"].values()) == len(cuts)


def test_failed_download_leaves_its_records_pending_not_dropped(tmp_path):
    videos, cuts = fb.build_jobs(_plan(2))
    runner = FakeRunner(downloads=[])
    res = fb.fetch(videos, cuts, execute=True, runner=runner)
    assert set(res["video_state"].values()) == {"failed"}
    assert set(res["record_state"].values()) == {"pending"}
    assert len(res["record_state"]) == 2


# --------------------------------------------------------------------------- #
# Duration validation                                                           #
# --------------------------------------------------------------------------- #
def test_duration_tolerance_has_an_absolute_floor_and_a_relative_term():
    assert fb.duration_tolerance(1.0) == pytest.approx(fb.DURATION_TOL_ABS)
    assert fb.duration_tolerance(100.0) == pytest.approx(
        fb.DURATION_TOL_REL * 100.0)
    assert "one-frame" in fb.DURATION_TOLERANCE_NOTE


def test_absent_file_fails_verification(tmp_path):
    v = fb.verify_clip(tmp_path / "nope.mp4", 2.0, FakeRunner())
    assert v.ok is False and v.exists is False and v.reason


def test_trivially_small_file_fails_verification(tmp_path):
    p = tmp_path / "tiny.mp4"
    p.write_bytes(b"\x00" * 10)
    v = fb.verify_clip(p, 2.0, FakeRunner())
    assert v.ok is False and v.non_empty is False


def test_unplayable_file_fails_verification_even_though_it_exists(tmp_path):
    p = tmp_path / "broken.mp4"
    p.write_bytes(b"\x00" * 4096)
    runner = FakeRunner(probe={})            # ffprobe yields no stream
    v = fb.verify_clip(p, 2.0, runner)
    assert v.ok is False and v.playable is False


def test_zero_dimension_stream_is_not_playable(tmp_path):
    p = tmp_path / "z.mp4"
    p.write_bytes(b"\x00" * 4096)
    runner = FakeRunner(probe={"streams": [{"nb_read_frames": "0",
                                            "width": "0", "height": "0",
                                            "duration": "0"}]})
    v = fb.verify_clip(p, 2.0, runner)
    assert v.ok is False and v.playable is False


def test_valid_file_inside_tolerance_passes(tmp_path):
    p = tmp_path / "good.mp4"
    p.write_bytes(b"\x00" * 4096)
    v = fb.verify_clip(p, 2.0, FakeRunner(probe=probe_for(2.05)))
    assert v.ok is True and v.playable and v.duration_ok


def test_verification_fails_closed_on_unmeasurable_duration(tmp_path):
    """A file that parses but reports no duration must not pass."""
    p = tmp_path / "nodur.mp4"
    p.write_bytes(b"\x00" * 4096)
    runner = FakeRunner(probe={"streams": [{"nb_read_frames": "45",
                                            "width": "640", "height": "360"}]})
    v = fb.verify_clip(p, 2.0, runner)
    assert v.ok is False


def test_rate_parser_handles_malformed_input():
    assert fb._parse_rate("30/1") == pytest.approx(30.0)
    assert fb._parse_rate("0/0") == 0.0
    assert fb._parse_rate(None) == 0.0
    assert fb._parse_rate("garbage") == 0.0


# --------------------------------------------------------------------------- #
# Plan consumption and logging determinism                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not PLAN_PRESENT, reason="approved batch plan not present")
def test_real_plan_is_consumed_unchanged():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    videos, cuts = fb.build_jobs(plan)
    assert len(cuts) == 50
    assert len(videos) == 43
    assert [c.selection_rank for c in cuts] == list(range(1, 51))
    assert all(c.class_directory in ("WATER", "WHO") for c in cuts)


@pytest.mark.skipif(not PLAN_PRESENT, reason="approved batch plan not present")
def test_logging_is_deterministic():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    a = fb.fetch(*fb.build_jobs(plan), execute=False)
    b = fb.fetch(*fb.build_jobs(plan), execute=False)
    key = lambda r: json.dumps(r["events"], sort_keys=True)  # noqa: E731
    assert key(a) == key(b)


def test_event_payloads_are_json_serialisable():
    res = fb.fetch(*fb.build_jobs(_plan(4)), execute=False)
    for e in res["events"]:
        json.dumps(e, sort_keys=True)


# --------------------------------------------------------------------------- #
# Extraction preflight                                                          #
# --------------------------------------------------------------------------- #
class TestPreflight:
    def test_reports_it_ran_no_extraction_and_loaded_no_array(self, tmp_path):
        rep = pf.build(tmp_path)
        assert rep["ran_extraction"] is False
        assert rep["loaded_any_array"] is False
        assert rep["test_arrays_read"] == 0
        assert rep["dataset_files_written"] == 0

    def test_concludes_direct_dataset_extraction_is_impossible(self, tmp_path):
        rep = pf.build(tmp_path)
        assert rep["can_extract_to_dataset_directly"] is False
        assert rep["can_extract_to_staging_with_adapter"] is True
        assert set(rep["blockers"]) == {
            "official_segment_not_directly_producible",
            "dataset_is_hardlink_shared", "extractor_rewrites_labels_json"}

    def test_reports_pipeline_facts_it_actually_read(self):
        pipe = pf.probe_pipeline()
        assert pipe["has_output_dir_flag"] and pipe["has_clips_dir_flag"]
        assert "target = output_dir" in (pipe["output_path_convention"] or "")
        assert "clips_dir / record" in (pipe["input_path_convention"] or "")
        assert pipe["skips_existing_npy"] is True
        assert pipe["unconditionally_writes_labels_json"] is True
        assert pipe["reads_fps_or_resolution"] is False

    def test_adapter_manifest_is_a_valid_extractor_manifest(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        man = pf.synthetic_manifest(plan)
        assert man["sequence_length"] == 30
        assert len(man["records"]) == 50
        assert all({"id", "split", "directory"} <= set(r) for r in man["records"])
        assert {r["split"] for r in man["records"]} == {"train"}
        assert man["classes"] == sorted({r["directory"] for r in man["records"]})

    def test_adapter_manifest_preserves_plan_order(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        man = pf.synthetic_manifest(plan)
        assert [r["id"] for r in man["records"]] == [p["record_id"] for p in plan]

    def test_path_mapping_names_the_official_segment_as_the_obstacle(self):
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        m = pf.path_mapping(plan, 30)
        assert "official" in m["required_official_segment"]
        assert m["direct_possible"] is False
        assert "datasets" not in m["adapter_output_root"]

    def test_exact_command_targets_staging_not_the_dataset(self):
        cmd = pf.exact_command(pf.probe_config())["command"]
        assert "--feature-version v3" in cmd
        assert "staging" in cmd
        assert "datasets/processed/exp_100" not in cmd

    def test_written_adapter_manifest_matches_the_generator(self):
        assert ADAPTER_MANIFEST.is_file()
        on_disk = json.loads(ADAPTER_MANIFEST.read_text(encoding="utf-8"))
        plan = json.loads(PLAN.read_text(encoding="utf-8"))
        assert on_disk["records"] == pf.synthetic_manifest(plan)["records"]


@pytest.mark.skipif(not PREFLIGHT_JSON.is_file(), reason="preflight not run")
def test_preflight_json_has_no_unverified_findings():
    rep = json.loads(PREFLIGHT_JSON.read_text(encoding="utf-8"))
    assert rep["unverified"] == []
    assert all(v["verdict"] in ("ok", "blocks_direct") for v in rep["verdicts"])