"""Experiment 5 recovery-ledger tests.

The ledger is an auditable data-management artifact, so the tests target the
properties that make it trustworthy rather than its output values:

* the record-id convention is rebuilt correctly, because every join depends on it
* URL normalisation is consistent, because the raw MS-ASL metadata is not
* the `nurse_` filename prefix does not break the MS-ASL join
* the review path actually routes bad records, exercised on synthetic metadata
  because no real record triggers it
* no test file is ever opened
* output is deterministic
* priority tiers encode the stated intent
"""
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import build_recovery_ledger as brl

REPO = Path(__file__).resolve().parents[2]
EXP100 = REPO / "ml_pipeline" / "datasets" / "processed" / "exp_100"
METADATA_PRESENT = Path(r"C:/Users/ASUS/Downloads/MS-ASL/MS-ASL/MSASL_train.json").is_file()


# --------------------------------------------------------------------------- #
# Conventions everything else depends on                                        #
# --------------------------------------------------------------------------- #
def test_record_id_uses_the_full_split_index_not_the_filtered_subset():
    """`source_index` indexes the whole annotation list.

    Verified against the real metadata in the provenance investigation: if this
    indexed the labels<100 subset instead, every record after the first of a
    class would silently join to the wrong clip.
    """
    assert brl.record_id_for("train", 0, 38) == "train_000000_c038"
    assert brl.record_id_for("val", 1190, 71) == "val_001190_c071"
    assert brl.record_id_for("test", 4169, 999 if False else 99) == "test_004169_c099"


@pytest.mark.parametrize("raw,expected", [
    ("https://www.youtube.com/watch?v=abc123", "yt:abc123"),
    ("www.youtube.com/watch?v=abc123", "yt:abc123"),
    ("http://www.youtube.com/watch?v=abc123", "yt:abc123"),
    ("  HTTPS://WWW.YouTube.com/watch?v=ABC123  ", "yt:abc123"),
    ("", ""),
    (None, ""),
])
def test_url_normalisation_absorbs_the_metadata_inconsistency(raw, expected):
    assert brl.norm_url(raw) == expected


def test_url_normalisation_is_collision_free_on_the_two_real_formats():
    """The metadata mixes the two forms; unnormalised they look like different
    videos, which would understate cross-split overlap."""
    a = brl.norm_url("https://www.youtube.com/watch?v=XyZ123")
    b = brl.norm_url("www.youtube.com/watch?v=XyZ123")
    assert a == b
    assert brl.video_id_of("https://www.youtube.com/watch?v=XyZ123") == "XyZ123"
    assert brl.video_id_of("www.youtube.com/watch?v=XyZ123") == "XyZ123"


def test_test_split_is_declared_never_open():
    assert brl.NO_OPEN_SPLITS == ("test",)
    assert "test" in brl.NO_OPEN_SPLITS


def test_describe_npy_refuses_to_open_a_test_file(tmp_path):
    """A guard test: describe_npy must not touch the file for a test split."""
    f = tmp_path / "x.npy"
    f.write_bytes(b"not-a-real-npy-file")
    out = brl.describe_npy(f, "test")
    assert out["shape"] is None
    assert out["shape_known"] is False
    assert out["shape_reason"] == brl.NO_OPEN_SHAPE
    assert out["is_prenormalized_known"] is False

    with pytest.raises(Exception):
        brl.describe_npy(f, "train")   # it does try to read a non-test file


# --------------------------------------------------------------------------- #
# Priority tiers                                                                #
# --------------------------------------------------------------------------- #
class _Meta:
    """Minimal stand-in for Metadata, so tiering can be tested in isolation."""

    def __init__(self, records):
        self.records = records
        self.classes = sorted({r["class_directory"] for r in records})
        by = {}
        for r in records:
            by.setdefault(r["split"], {})[r["record_id"]] = r
        self.available = by


def _rec(rid, d, signer, split="train", url=None, start=0.0, end=2.0, label=0):
    """A synthetic candidate record.

    Every record gets its own source video by default, so a test only trips the
    duplicate-window rule when it passes an explicit shared `url`.
    """
    if url is None:
        url = f"https://www.youtube.com/watch?v=vid-{rid}"
    duration = (end - start if isinstance(start, (int, float))
                and isinstance(end, (int, float)) else None)
    return {"record_id": rid, "split": split, "class_directory": d,
            "msasl_label": label, "gloss": d.lower(), "signer_id": signer,
            "signer_known": signer is not None,
            "source_video_url": url or None,
            "url_known": bool(brl.norm_url(url)),
            "source_video_key": brl.norm_url(url),
            "source_video_id": brl.video_id_of(url),
            "start_time": start, "end_time": end,
            "duration_seconds": duration,
            "window_known": start is not None and end is not None,
            "width": 640, "height": 360, "fps": 30.0, "geometry_known": True,
            "org_text": d, "source_index": 0}


def _disk_row(rid, d, signer):
    """A minimal already-extracted train row."""
    return {"record_id": rid, "msasl_record_id": rid, "split": "train",
            "source_class": "official", "class_directory": d,
            "msasl_joined": True, "signer_id": signer, "signer_known": signer is not None,
            "source_video_key": f"yt:disk-{rid}"}


def test_tier_zero_is_a_class_with_no_extracted_examples():
    meta = _Meta([_rec("train_000001_c001", "ZERO", 5)])
    queue, _ = brl.build_recovery_queue(meta, [], {})
    assert len(queue) == 1
    assert queue[0]["priority_tier"] == 0
    assert "zero extracted" in queue[0]["priority_reason"]


def test_tier_one_is_a_new_signer_for_a_covered_class():
    meta = _Meta([_rec("train_000001_c002", "COVERED", 1),
                  _rec("train_000002_c002", "COVERED", 2)])
    rows = [_disk_row("train_000000_c002", "COVERED", 1)]
    queue, review = brl.build_recovery_queue(meta, rows, {})
    assert review == []
    by_signer = {r["signer_id"]: r["priority_tier"] for r in queue}
    # signer 1 is already represented and the class is thin -> tier 2
    # signer 2 would be new -> tier 1, and therefore ranks first
    assert by_signer == {1: 2, 2: 1}
    assert queue[0]["signer_id"] == 2
    assert queue[0]["signer_already_in_class"] is False
    assert queue[0]["priority_rank"] == 1


def test_existing_signer_in_a_low_coverage_class_lands_in_tier_two():
    meta = _Meta([_rec("train_000001_c003", "SPARSE", 1)])
    rows = [_disk_row("train_000000_c003", "SPARSE", 1)]
    queue, _ = brl.build_recovery_queue(meta, rows, {})
    assert queue[0]["priority_tier"] == 2


def test_existing_signer_in_a_well_covered_class_lands_in_tier_three():
    """Tier 3 needs >=5 *distinct* signers already on disk, not five files."""
    rows = [_disk_row("train_00000%d_c004" % i, "DENSE", i) for i in range(6)]
    meta = _Meta([_rec("train_000009_c004", "DENSE", 1)])
    queue, _ = brl.build_recovery_queue(meta, rows, {})
    assert queue[0]["priority_tier"] == 3
    assert queue[0]["signer_already_in_class"] is True


def test_new_signers_available_counts_only_absent_signers():
    rows = [_disk_row("train_000000_c005", "M", 1),
            _disk_row("train_000001_c005", "M", 2)]
    meta = _Meta([_rec("train_000010_c005", "M", 1),
                  _rec("train_000011_c005", "M", 2),
                  _rec("train_000012_c005", "M", 3),
                  _rec("train_000013_c005", "M", 4)])
    queue, _ = brl.build_recovery_queue(meta, rows, {})
    assert all(r["new_signers_available_in_class"] == 2 for r in queue)
    assert all(r["available_signers_in_class"] == 4 for r in queue)
    assert all(r["extracted_signers_in_class"] == 2 for r in queue)


def test_records_already_on_disk_are_never_queued():
    meta = _Meta([_rec("train_000001_c006", "M", 1)])
    rows = [_disk_row("train_000001_c006", "M", 1)]
    queue, review = brl.build_recovery_queue(meta, rows, {})
    assert queue == [] and review == []


def test_records_recorded_dead_are_never_queued():
    meta = _Meta([_rec("train_000001_c007", "M", 1)])
    queue, review = brl.build_recovery_queue(meta, [], {"train_000001_c007": True})
    assert queue == [] and review == []


# --------------------------------------------------------------------------- #
# The review path, which no real record triggers                                 #
# --------------------------------------------------------------------------- #
def test_duplicate_source_video_windows_go_to_review_not_the_queue():
    meta = _Meta([_rec("train_000001_c008", "M", 1, url="u1", start=0.0, end=2.0),
                  _rec("train_000002_c008", "M", 2, url="u1", start=0.0, end=2.0)])
    queue, review = brl.build_recovery_queue(meta, [], {})
    assert len(queue) == 1
    assert len(review) == 1
    assert "duplicate source-video window" in review[0]["review_reason"]
    assert review[0]["review_rank"] == 1


def test_incomplete_metadata_goes_to_review_and_is_never_discarded():
    """The four provenance fields the queue depends on are checked explicitly."""
    meta = _Meta([
        _rec("train_000001_c009", "M", None),                 # no signer
        _rec("train_000002_c009", "M", 1, url=""),            # no url
        _rec("train_000003_c009", "M", 1, start=None, end=None),  # no window
    ])
    for r in list(meta.available["train"].values()):
        pass
    # force the geometry gap on one record
    meta.available["train"]["train_000002_c009"]["geometry_known"] = False

    queue, review = brl.build_recovery_queue(meta, [], {})
    assert queue == []
    assert len(review) == 3
    assert all("incomplete metadata" in r["review_reason"] for r in review)
    assert {r["record_id"] for r in review} == {
        "train_000001_c009", "train_000002_c009", "train_000003_c009"}
    assert any("signer_id" in r["review_reason"] for r in review)
    assert any("source_video_url" in r["review_reason"] for r in review)
    assert any("window" in r["review_reason"] for r in review)
    assert any("frame_geometry" in r["review_reason"] for r in review)


def test_queue_and_review_are_mutually_exclusive():
    meta = _Meta([_rec("train_000001_c010", "M", 1),
                  _rec("train_000002_c010", "M", None)])
    queue, review = brl.build_recovery_queue(meta, [], {})
    assert not ({r["record_id"] for r in queue} & {r["record_id"] for r in review})


# --------------------------------------------------------------------------- #
# Signer round-robin                                                            #
# --------------------------------------------------------------------------- #
def test_queue_interleaves_signers_so_a_short_prefix_is_diverse():
    """Without round-robin the first N of a class are all one signer, which
    defeats the purpose of a diversity-ranked queue."""
    recs = [_rec("train_%06d_c011" % i, "M", signer)
            for i, signer in enumerate([1, 1, 1, 2, 2, 3])]
    meta = _Meta(recs)
    queue, _ = brl.build_recovery_queue(meta, [], {})
    assert [r["signer_id"] for r in queue[:3]] == [1, 2, 3]
    assert len({r["signer_id"] for r in queue[:3]}) == 3


# --------------------------------------------------------------------------- #
# Duplicate detection                                                           #
# --------------------------------------------------------------------------- #
def test_exact_content_duplicates_are_marked_against_a_deterministic_keeper():
    rows = [
        {"local_path": "b.npy", "record_id": "train_2", "kind": "npy", "split": "train",
         "class_directory": "M", "content_sha256": "deadbeef"},
        {"local_path": "a.npy", "record_id": "train_1", "kind": "npy", "split": "train",
         "class_directory": "M", "content_sha256": "deadbeef"},
    ]
    out = brl.mark_duplicates(rows)
    assert len(out["exact_content_duplicates"]) == 1
    d = out["exact_content_duplicates"][0]
    assert d["kept"] == "a.npy"          # lexicographically first path wins
    assert d["duplicate"] == "b.npy"
    assert d["same_record_id"] is False
    assert rows[0]["duplicate_of"] == "a.npy"
    assert rows[1]["duplicate_of"] is None


def test_files_without_a_hash_are_never_called_duplicates():
    rows = [{"local_path": "x.npy", "record_id": "a", "kind": "npy", "split": "test",
             "class_directory": "M", "content_sha256": None}]
    out = brl.mark_duplicates(rows)
    assert out["exact_content_duplicates"] == []
    assert out["hash_coverage"]["files_without_known_hash"] == 1
    assert out["hash_coverage"]["without_known_hash_are_all_test"] is True


def test_two_records_on_one_video_with_different_windows_are_reported():
    rows = [
        {"local_path": "a", "record_id": "train_1", "kind": "mp4", "split": "train",
         "class_directory": "M", "content_sha256": "a", "source_video_key": "yt:z",
         "window_known": True, "start_time": 0.0, "end_time": 2.0},
        {"local_path": "b", "record_id": "train_2", "kind": "mp4", "split": "train",
         "class_directory": "M", "content_sha256": "b", "source_video_key": "yt:z",
         "window_known": True, "start_time": 5.0, "end_time": 7.0},
    ]
    out = brl.mark_duplicates(rows)
    assert len(out["same_video_window_records"]) == 1
    assert out["same_video_window_records"][0]["identical_window"] is False


# --------------------------------------------------------------------------- #
# End-to-end against the real repository                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not EXP100.is_dir(), reason="exp_100 dataset not present")
class TestRealBuild:
    @pytest.fixture(scope="class")
    def built(self):
        tmp = Path(tempfile.mkdtemp(prefix="ledger_test_"))
        result = brl.build(EXP100, tmp)
        result["_dir"] = tmp
        yield result
        shutil.rmtree(tmp, ignore_errors=True)

    def test_all_validation_checks_pass(self, built):
        report = brl.validate(built)
        assert report["failed_checks"] == []
        assert report["all_passed"] is True
        assert len(report["checks"]) >= 20

    def test_official_counts_match_the_frozen_dataset(self, built):
        rows = built["file_ledger"]
        npy = [r for r in rows if r["kind"] == "npy" and r["source_class"] == "official"]
        assert sum(1 for r in npy if r["split"] == "train") == 705
        assert sum(1 for r in npy if r["split"] == "val") == 226
        assert sum(1 for r in npy if r["split"] == "test") == 365
        assert sum(1 for r in rows if r["kind"] == "npy"
                   and r["source_class"] == "auxiliary") == 191

    def test_every_official_file_joins_to_msasl(self, built):
        official = [r for r in built["file_ledger"] if r["kind"] == "npy"
                    and r["source_class"] == "official"]
        assert all(r["msasl_joined"] for r in official)
        assert all(r["signer_known"] for r in official)

    def test_auxiliary_files_are_not_claimed_to_join_msasl(self, built):
        aux = [r for r in built["file_ledger"] if r["kind"] == "npy"
               and r["source_class"] == "auxiliary"]
        assert len(aux) == 191
        assert not any(r["msasl_joined"] for r in aux)

    def test_the_24_nurse_files_are_prenormalized_and_joined(self, built):
        nurse = [r for r in built["file_ledger"]
                 if r["record_id"].startswith("nurse_")]
        assert len(nurse) == 24
        assert all(r["is_prenormalized"] is True for r in nurse)
        assert all(r["msasl_joined"] for r in nurse)
        # the filename prefix must not leak into the joined record id
        assert all(r["msasl_record_id"] == r["record_id"][len("nurse_"):]
                   for r in nurse)
        assert all(r["msasl_record_id"] in built["meta"].records for r in nurse)

    def test_no_test_file_was_opened(self, built):
        for r in built["file_ledger"]:
            if r["split"] == "test":
                assert r["content_sha256"] is None
                assert r["content_hash_known"] is False
                assert r["content_hash_reason"] == brl.NO_OPEN_HASH
                assert r["shape"] is None
                assert r["shape_known"] is False

    def test_test_records_are_never_queued(self, built):
        assert built["queue"], "expected a non-empty train recovery queue"
        assert all(r["record_id"].startswith("train_") for r in built["queue"])
        assert all(r["record_id"].startswith("train_") for r in built["review"])

    def test_no_queued_record_is_on_disk_or_dead(self, built):
        have = {r.get("msasl_record_id") for r in built["file_ledger"]
                if r["split"] == "train"
                and r["source_class"] in ("official", "official_clip")} - {None}
        dead = built["dead"]
        assert not any(r["record_id"] in have or dead.get(r["record_id"])
                       for r in built["queue"])

    def test_queue_is_train_only_and_val_test_stay_isolated(self, built):
        rows = {s["split"]: s for s in built["splits"]}
        assert rows["test"]["records_never_attempted"] == 0
        assert rows["test"]["records_on_disk"] == 367

    def test_no_signer_or_video_leakage_on_disk(self, built):
        ov = built["leakage"]
        assert ov["extracted_signer_overlap"] == {
            "train_val": 0, "train_test": 0, "val_test": 0}
        assert ov["extracted_video_overlap"] == {
            "train_val": 0, "train_test": 0, "val_test": 0}

    def test_ranks_are_dense_and_unique(self, built):
        ranks = [r["priority_rank"] for r in built["queue"]]
        assert ranks == list(range(1, len(built["queue"]) + 1))

    def test_split_summary_agrees_with_the_queue_length(self, built):
        train_row = next(s for s in built["splits"] if s["split"] == "train")
        assert train_row["records_never_attempted"] == (len(built["queue"])
                                                        + len(built["review"]))

    def test_coverage_table_is_complete(self, built):
        cov = built["coverage"]
        assert len(cov) == 3 * len(built["meta"].classes)
        assert {c["split"] for c in cov} == {"train", "val", "test"}
        for c in cov:
            assert c["extracted_records"] <= c["available_records"]
            assert c["extracted_signers"] <= c["available_signers"]
            assert c["remaining_new_signers"] == (c["available_signers"]
                                                  - c["extracted_signers"])


@pytest.mark.skipif(not (EXP100.is_dir() and METADATA_PRESENT),
                    reason="dataset or MS-ASL metadata not present")
def test_build_is_byte_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    brl.build(EXP100, a)
    brl.build(EXP100, b)
    names = sorted(p.name for p in a.iterdir())
    assert names == sorted(p.name for p in b.iterdir())
    for n in names:
        assert brl.sha256_file(a / n) == brl.sha256_file(b / n), n


@pytest.mark.skipif(not (EXP100.is_dir() and METADATA_PRESENT),
                    reason="dataset or MS-ASL metadata not present")
def test_builder_writes_no_network_or_training_imports():
    """The ledger must be incapable of downloading or training."""
    import inspect
    src = inspect.getsource(brl)
    for banned in ("yt_dlp", "requests", "urllib", "urlopen", "socket",
                   "subprocess", "tensorflow", "keras", "torch",
                   "fit(", "model.compile", "sklearn"):
        assert banned not in src, banned


@pytest.mark.skipif(not (EXP100.is_dir() and METADATA_PRESENT),
                    reason="dataset or MS-ASL metadata not present")
def test_output_dir_is_isolated_from_existing_artifacts():
    assert brl.OUT.name == "exp_100_recovery_ledger"
    assert "experiment_ledger" not in str(brl.DATA)
    # the dataset and clip roots are read-only inputs
    assert brl.OUT not in (brl.DATA, brl.CLIPS)