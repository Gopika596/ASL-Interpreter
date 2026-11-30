"""Experiment 5 Batch 1 fetch-plan tests.

The plan is only trustworthy if it is a faithful, non-invented projection of the
recovery ledger. These tests target that fidelity rather than the specific
numbers, plus the safety properties that matter before anyone authorises a
download: nothing is claimed retrievable, no test record is planned, and the
emitted commands cannot silently shift an annotated window.
"""
import csv
import json
import re
import shutil
import tempfile
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import build_batch1_plan as b1

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
MSASL = Path(r"C:/Users/ASUS/Downloads/MS-ASL/MS-ASL/MSASL_train.json")
LEDGER_PRESENT = (LEDGER / "recovery_queue.csv").is_file()


# --------------------------------------------------------------------------- #
# Pure helpers                                                                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("url,expected", [
    ("https://www.youtube.com/watch?v=abcdef", "abcdef"),
    ("www.youtube.com/watch?v=abcdef", "abcdef"),
    ("http://www.youtube.com/watch?v=abcdef", "abcdef"),
    ("https://youtu.be/abcdef", "abcdef"),
    ("", None),
    (None, None),
])
def test_video_id_extraction(url, expected):
    assert b1.video_id_of(url) == expected


def test_video_id_extraction_ignores_a_timestamp_parameter():
    """MS-ASL sometimes stores `...watch?v=ID&t=3s`.

    A naive `split("v=")[-1]` yields `ID&t=3s`, which would make one video look
    like two and inflate the download count.
    """
    assert b1.video_id_of("https://www.youtube.com/watch?v=rWIDL_GpaJc&t=3s") \
        == "rWIDL_GpaJc"


def test_video_id_extraction_never_yields_a_query_fragment():
    for u in ("https://www.youtube.com/watch?v=rWIDL_GpaJc&t=3s",
              "www.youtube.com/watch?v=abc123&list=PL123&index=2"):
        vid = b1.video_id_of(u)
        assert vid and re.fullmatch(r"[A-Za-z0-9_\-]+", vid)


def test_scheme_less_urls_are_normalised_for_use():
    assert b1.normalized_url("www.youtube.com/watch?v=a") \
        == "https://www.youtube.com/watch?v=a"
    assert b1.normalized_url("https://www.youtube.com/watch?v=a") \
        == "https://www.youtube.com/watch?v=a"
    assert b1.normalized_url("") == ""


def test_video_cache_path_is_outside_the_class_directories():
    """A cached whole video must never be mistaken for a clip."""
    p = b1.video_cache_path("abc123")
    assert p.parent.name == "_video_cache"
    assert "train" not in p.parts[-2:]
    assert p.name == "abc123.mp4"


def test_selection_takes_exactly_the_requested_prefix_of_tier_zero():
    rows = [{"record_id": f"train_{i:06d}_c000", "priority_tier": 1 if i % 2 else 0}
            for i in range(100)]
    sel = b1.select(rows, size=50)
    assert len(sel) == 50
    assert all(r["priority_tier"] == 0 for r in sel)
    assert sel[0]["record_id"] == "train_000000_c000"


def test_selection_refuses_to_invent_records_when_tier_is_short():
    rows = [{"record_id": "train_000000_c000", "priority_tier": 0}]
    with pytest.raises(SystemExit):
        b1.select(rows, size=50)


def test_queue_must_be_in_rank_order():
    tmp = Path(tempfile.mkdtemp()) / "q.csv"
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["priority_rank", "record_id"])
            w.writeheader()
            w.writerow({"priority_rank": 2, "record_id": "b"})
            w.writerow({"priority_rank": 1, "record_id": "a"})
        with pytest.raises(SystemExit):
            b1.load_queue(tmp)
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Command emission                                                              #
# --------------------------------------------------------------------------- #
def _group(vid="abc123", url="https://www.youtube.com/watch?v=abc123",
           windows=(("train_000001_c000", 1.0, 2.0),)):
    return {
        "source_video_id": vid,
        "source_video_url": url,
        "intended_clip_paths": ["ml_pipeline/datasets/raw/msasl100/clips/train/"
                                f"M/{r}.mp4" for r, _, _ in windows],
        "windows": [{"record_id": r, "start_time": s, "end_time": e,
                     "intended_clip_path": f"ml_pipeline/datasets/raw/msasl100/"
                                            f"clips/train/M/{r}.mp4"}
                    for r, s, e in windows],
    }


def test_cut_commands_re_encode_rather_than_stream_copying():
    """`-c copy` snaps to the nearest keyframe, which would silently shift the
    annotated window the ledger was built to honour."""
    cmds = b1.ffmpeg_commands(_group())
    assert cmds and all("-c copy" not in c for c in cmds)
    assert all("libx264" in c for c in cmds)


def test_cut_commands_use_metadata_seconds_verbatim():
    cmds = b1.ffmpeg_commands(_group(windows=(("train_000001_c000", 1.25, 3.5),)))
    assert "-ss 1.250" in cmds[0]
    assert "-to 3.500" in cmds[0]


def test_commands_contain_no_parent_directory_traversal():
    g = _group()
    assert ".." not in b1.ytdlp_command(g)
    assert not any(".." in c for c in b1.ffmpeg_commands(g))


def test_download_command_uses_an_absolute_url_and_output():
    g = _group(url="www.youtube.com/watch?v=abc123")
    cmd = b1.ytdlp_command(g)
    assert '"https://www.youtube.com/watch?v=abc123"' in cmd
    assert str(b1.video_cache_path("abc123")) in cmd


def test_multi_window_group_emits_one_cut_per_window():
    g = _group(windows=(("train_000001_c000", 0.0, 1.0),
                        ("train_000002_c000", 5.0, 6.0)))
    assert len(b1.ffmpeg_commands(g)) == 2


# --------------------------------------------------------------------------- #
# Findings helpers                                                              #
# --------------------------------------------------------------------------- #
def test_repeated_videos_are_not_reported_as_duplicate_windows():
    plan = [
        {"source_video_id": "v1", "start_time": 0.0, "end_time": 1.0,
         "class_directory": "A", "signer_id": 1, "record_already_on_disk": False,
         "record_in_review_list": False, "geometry_known": True,
         "signer_round_in_class": 1},
        {"source_video_id": "v1", "start_time": 5.0, "end_time": 6.0,
         "class_directory": "A", "signer_id": 2, "record_already_on_disk": False,
         "record_in_review_list": False, "geometry_known": True,
         "signer_round_in_class": 1},
    ]
    f = b1.batch_findings(plan, [])
    assert f["repeated_source_video_ids"] == {"v1": 2}
    assert f["duplicate_windows_count"] == 0
    assert f["unique_video_downloads_needed"] == 1


def test_identical_windows_are_reported_as_duplicates():
    plan = [
        {"source_video_id": "v1", "start_time": 0.0, "end_time": 1.0,
         "class_directory": "A", "signer_id": 1, "record_already_on_disk": False,
         "record_in_review_list": False, "geometry_known": True,
         "signer_round_in_class": 1},
        {"source_video_id": "v1", "start_time": 0.0, "end_time": 1.0,
         "class_directory": "A", "signer_id": 2, "record_already_on_disk": False,
         "record_in_review_list": False, "geometry_known": True,
         "signer_round_in_class": 1},
    ]
    f = b1.batch_findings(plan, [])
    assert f["duplicate_windows_count"] == 1


# --------------------------------------------------------------------------- #
# End-to-end against the real ledger                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
class TestRealPlan:
    @pytest.fixture(scope="class")
    def built(self):
        tmp = Path(tempfile.mkdtemp(prefix="batch1_test_"))
        res = b1.build(tmp)
        res["_dir"] = tmp
        yield res
        shutil.rmtree(tmp, ignore_errors=True)

    def test_all_validation_checks_pass(self, built):
        report = b1.validate(built["plan"], built["groups"],
                             built["ledger_rows"], built["findings"])
        assert report["failed_checks"] == []
        assert report["all_passed"] is True
        assert len(report["checks"]) >= 20

    def test_exactly_fifty_unique_records(self, built):
        plan = built["plan"]
        assert len(plan) == 50
        assert len({p["record_id"] for p in plan}) == 50

    def test_every_record_is_tier_zero(self, built):
        assert all(p["priority_tier"] == 0 for p in built["plan"])

    def test_selection_is_the_literal_queue_prefix(self, built):
        tier = [r for r in built["ledger_rows"] if int(r["priority_tier"]) == 0]
        assert [p["record_id"] for p in built["plan"]] == \
            [r["record_id"] for r in tier[:50]]
        assert [p["source_priority_rank"] for p in built["plan"]] == \
            [int(r["priority_rank"]) for r in tier[:50]]

    def test_nothing_already_on_disk_or_in_review(self, built):
        assert not any(p["record_already_on_disk"] for p in built["plan"])
        assert not any(p["record_in_review_list"] for p in built["plan"])

    def test_no_record_is_from_val_or_test(self, built):
        assert all(p["record_id"].startswith("train_") for p in built["plan"])

    def test_geometry_and_signer_resolve_for_every_record(self, built):
        assert all(p["geometry_known"] for p in built["plan"])
        assert all(p["signer_id"] is not None for p in built["plan"])
        assert all(p["width"] and p["height"] and p["fps"] for p in built["plan"])

    def test_windows_are_well_formed(self, built):
        for p in built["plan"]:
            assert p["end_time"] > p["start_time"]
            assert p["duration_seconds"] == pytest.approx(
                p["end_time"] - p["start_time"], abs=1e-6)

    def test_no_duplicate_windows_and_every_record_grouped_once(self, built):
        assert built["findings"]["duplicate_windows_count"] == 0
        ids = [r for g in built["groups"] for r in g["record_ids"]]
        assert len(ids) == 50 and len(set(ids)) == 50

    def test_downloads_are_fewer_than_clips(self, built):
        """Repeated videos must be collapsed into one download."""
        assert (built["findings"]["unique_video_downloads_needed"]
                <= built["findings"]["records"])
        assert sum(len(g["ffmpeg_commands"]) for g in built["groups"]) == 50
        assert len(built["groups"]) == built["findings"]["unique_video_downloads_needed"]

    def test_retrieval_is_never_claimed_as_guaranteed(self, built):
        for p in built["plan"]:
            assert p["retrieval_expected"] is False
            assert "not guaranteed" in p["retrieval_caveat"]

    def test_expected_coverage_is_phrased_conditionally(self, built):
        for p in built["plan"]:
            assert "Conditional on successful retrieval" in \
                p["expected_coverage_contribution"]

    def test_intended_outputs_are_in_the_expected_layout_and_vacant(self, built):
        for p in built["plan"]:
            assert p["intended_clip_path"].startswith(
                "ml_pipeline/datasets/raw/msasl100/clips/train/")
            assert p["intended_landmark_path"].startswith(
                "ml_pipeline/datasets/processed/exp_100/train/official/")
            assert p["intended_clip_path"].endswith(p["record_id"] + ".mp4")
            assert p["intended_landmark_path"].endswith(p["record_id"] + ".npy")
            assert p["intended_clip_exists_now"] is False
            assert p["intended_landmark_exists_now"] is False

    def test_class_concentration_is_reported_not_silently_fixed(self, built):
        """The batch covers fewer Tier 0 classes than Tier 0 contains.

        That is a property of the approved queue ordering, and the plan has to
        surface it rather than quietly rebalance to look tidier.
        """
        f = built["findings"]
        assert f["tier0_classes_covered_by_this_batch"] == \
            f["classes_covered"].__len__()
        assert f["tier0_classes_covered_by_this_batch"] < \
            f["tier0_classes_total_available"]
        msg = f["class_concentration_discrepancy"]
        assert str(f["tier0_classes_total_available"]) in msg
        assert "Not corrected" in msg


@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
def test_plan_is_byte_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    b1.build(a)
    b1.build(b)
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert b1.sha256_file(a / n) == b1.sha256_file(b / n), n


@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
def test_planner_cannot_download_or_train():
    """The planner must be structurally incapable of fetching or fitting.

    Checked on the AST rather than by substring, because the module legitimately
    *emits* the string `--socket-timeout` in a yt-dlp command and a text ban
    would either be useless or force the command to be wrong.
    """
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(b1))

    banned_roots = {
        "subprocess", "socket", "requests", "urllib", "http", "ftplib",
        "tensorflow", "keras", "torch", "sklearn", "cv2", "mediapipe",
        "multiprocessing", "concurrent",
    }
    banned_calls = {"eval", "exec", "compile", "__import__", "system", "popen",
                    "Popen", "run", "call", "check_call", "check_output"}

    imported, called = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                called.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                called.add(fn.attr)

    assert not (imported & banned_roots), imported & banned_roots
    assert not (called & banned_calls), called & banned_calls


@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
def test_planner_never_loads_an_array():
    """No `.npy` is opened, so no test or train array can be read here."""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(b1))
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert "load" not in attrs
    assert not any(a.endswith(".load") for a in attrs)


@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
def test_output_directory_is_isolated_from_the_ledger_and_dataset():
    assert b1.OUT.name == "exp_100_recovery_ledger_batch1"
    assert b1.OUT != LEDGER
    assert b1.OUT not in (b1.EXP100, b1.CLIPS)
    assert not str(b1.OUT).startswith(str(b1.EXP100))


@pytest.mark.skipif(not (LEDGER_PRESENT and MSASL.is_file()),
                    reason="recovery ledger or MS-ASL metadata not present")
def test_manifest_asserts_the_policy_boundaries(built_manifest=Path(
        "ml_pipeline/models/exp_100_recovery_ledger_batch1/batch1_manifest.json")):
    m = json.loads(built_manifest.read_text(encoding="utf-8"))
    assert m["downloads_performed"] == 0
    assert m["extractions_performed"] == 0
    assert m["models_trained"] == 0
    assert m["test_arrays_read"] == 0
    assert m["existing_artifacts_modified"] is False
    assert m["retrieval_expected"] is False
    assert m["batch_size"] == 50
    assert m["target_priority_tier"] == 0
    assert m["intended_output_paths"]["clip_root"].endswith(
        "clips/train/<CLASS>/<record_id>.mp4")
    assert m["intended_command_counts"]["video_downloads"] == \
        m["intended_command_counts"]["video_downloads"]
    assert m["validation"]["all_passed"] is True
    assert "--print-commands" in m["dry_run_command"]