"""Unit tests for the Day 5 acquisition pipeline.

These cover the properties that silently corrupt an acquisition run if they
regress: frame-index -> timestamp conversion, video-boundary checks, hand-run
trimming, quality gating, sequence validation and duplicate rejection.

The Day 4 bug (frame indices passed where yt-dlp wanted seconds) is pinned by
`test_section_string_converts_frames_to_seconds`.
"""
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml_pipeline.training.day5 import acquisition_core as core

ROOT = Path(__file__).resolve().parents[2]
FFMPEG_BIN = core.FFMPEG_BIN


# --------------------------------------------------------------- helpers -- #
def make_cand(**kw):
    base = dict(gloss="DRINK", url="https://www.youtube.com/watch?v=ABC123",
                video_id="ABC123", frame_start=5710, frame_end=5831,
                source="northtexas", signer_id=121)
    base.update(kw)
    return core.Candidate(**base)


def fake_hand(seed=0):
    return (np.random.default_rng(seed).normal(size=(21, 3))).astype(np.float32)


# ----------------------------------------- frame index -> time conversion -- #
def test_frames_to_seconds_uses_frame_index_over_fps():
    assert core.frames_to_seconds(0, 30) == pytest.approx(0.0)
    assert core.frames_to_seconds(30, 30) == pytest.approx(1.0)
    assert core.frames_to_seconds(5710, 30) == pytest.approx(190.3333333, abs=1e-4)
    # 29.97 fps is the common YouTube rate and is NOT 30.
    assert core.frames_to_seconds(5710, 29.97) == pytest.approx(190.5238572, abs=1e-4)
    # the two rates must actually diverge, or the test proves nothing
    assert core.frames_to_seconds(5710, 30) != pytest.approx(
        core.frames_to_seconds(5710, 29.97), abs=1e-2)


def test_frames_to_seconds_rejects_non_positive_fps():
    with pytest.raises(ValueError):
        core.frames_to_seconds(10, 0)
    with pytest.raises(ValueError):
        core.frames_to_seconds(10, -1)


def test_section_string_converts_frames_to_seconds():
    """Regression test for the Day 4 bug: frames must not be sent as seconds."""
    c = make_cand(frame_start=5710, frame_end=5831)
    s = core.section_string(c, 30.0)
    # 5710/30 = 190.333 ; end is exclusive, so (5831+1)/30 = 194.400
    assert s == "*190.333-194.400"
    # The historical failure was emitting the raw frame numbers.
    assert "5710" not in s and "5831" not in s


def test_section_string_end_is_exclusive_and_covers_last_frame():
    c = make_cand(frame_start=0, frame_end=0)
    # a single-frame window still has to be non-degenerate
    assert core.section_string(c, 30.0) == "*0.000-0.033"
    c = make_cand(frame_start=100, frame_end=102)
    start, end = core.section_string(c, 30.0).lstrip("*").split("-")
    assert float(end) - float(start) == pytest.approx(3 / 30, abs=1e-3)


def test_section_string_rejects_degenerate_window():
    with pytest.raises(ValueError):
        core.section_string(make_cand(frame_start=50, frame_end=40), 30.0)


# --------------------------------------------------------- video boundary -- #
def test_window_within_video_is_inclusive_of_last_frame():
    c = make_cand(frame_start=0, frame_end=99)
    assert core.window_within_video(c, 100) is True
    assert core.window_within_video(c, 99) is False
    assert core.window_within_video(c, 0) is False


def test_window_within_video_rejects_negative_start():
    c = make_cand(frame_start=-1, frame_end=10)
    assert core.window_within_video(c, 100) is False


# ---------------------------------------------------------- run trimming -- #
@pytest.mark.parametrize("flags,expected", [
    ([], (0, -1, 0)),
    ([False] * 5, (0, -1, 0)),
    ([True], (0, 0, 1)),
    ([False, True, True, True, False], (1, 3, 3)),
    ([True, True, False, True, True, True, True], (3, 6, 4)),
    ([True] * 10, (0, 9, 10)),
])
def test_longest_true_run(flags, expected):
    assert core.longest_true_run(flags) == expected


def test_longest_true_run_ties_take_the_first():
    # two runs of equal length; the earlier one must win deterministically
    flags = [True, True, False, True, True]
    assert core.longest_true_run(flags) == (0, 1, 2)


def test_evaluate_clip_keeps_only_the_hand_present_run():
    """A window that is mostly rest must yield the contiguous sign segment."""
    frames = [fake_hand(i) for i in range(40)]
    flags = [False] * 10 + [True] * 25 + [False] * 5
    rep = core.evaluate_clip(frames, flags, frames_decoded=40, normalizer=None)
    assert rep.accepted is True
    assert rep.run_frames == (10, 34)
    assert rep.run_length == 25
    assert rep.raw_detect_rate == pytest.approx(0.625)


# --------------------------------------------- regression: wrong slicing ---- #
def test_detected_indices_maps_run_onto_hand_only_frame_list():
    """Regression: run indices are in decoded-frame space, the landmark list
    holds only detected frames. Slicing frames[run_start:] reads the wrong
    landmarks whenever the window opens with rest frames."""
    flags = [False] * 10 + [True] * 5
    # 5 landmarks exist, for decoded frames 10..14
    frames = [fake_hand(i) for i in range(5)]
    rep = core.evaluate_clip(frames, flags, frames_decoded=15, normalizer=None,
                             min_run=5, min_motion=0.0)
    assert rep.accepted is True
    lo, hi = core.detected_indices(flags, rep.run_frames[0], rep.run_length)
    assert (lo, hi) == (0, 5)
    assert len(frames[lo:hi]) == rep.run_length


def test_detected_indices_handles_interleaved_gaps():
    #      idx: 0  1  2  3  4  5  6  7  8  9 10 11
    flags = [False] * 5 + [True] * 3 + [False] * 4 + [True] * 2
    # run starts at decoded index 9; 3 landmarks (indices 5-7) precede it
    assert core.detected_indices(flags, 9, 2) == (3, 5)
    assert core.detected_indices(flags, 5, 3) == (0, 3)


def test_detected_indices_rejects_out_of_range():
    flags = [True] * 5
    assert core.detected_indices(flags, 0, 6) is None
    assert core.detected_indices(flags, 10, 1) is None
    assert core.detected_indices(flags, 0, 0) is None


def test_evaluate_clip_rejects_when_landmarks_shorter_than_run():
    """A run claiming 30 detected frames but only 5 landmarks captured must
    be rejected, not silently truncated."""
    flags = [True] * 30
    frames = [fake_hand(i) for i in range(5)]
    rep = core.evaluate_clip(frames, flags, frames_decoded=30, normalizer=None)
    assert rep.accepted is False
    assert "misalignment" in rep.reason


# ------------------------------------ regression: motion energy on the ---- #
# right scale. Raw MediaPipe landmarks are image-normalised (~0.1 across a
# hand), so raw displacement understates motion by >10x and every real sign
# falls under the threshold.
def test_motion_energy_is_measured_on_the_normalised_sequence():
    """The sign must change SHAPE, not just position: wrist-centering and
    palm-scaling remove pure translation, so a sliding hand correctly scores
    zero energy while a signing hand does not."""
    signing = []
    for i in range(30):
        spread = 0.3 + 0.15 * np.sin(i / 3.0)      # fingers opening and closing
        signing.append(np.stack([
            np.linspace(0, spread, 21),
            np.linspace(0, 0.5 + 0.4 * np.cos(i / 4.0), 21),
            np.zeros(21),
        ], axis=-1).astype(np.float32))
    flags = [True] * 30

    sliding = [np.stack([np.linspace(0, 1, 21) * 0.3 + i * 0.01,
                         np.linspace(0, 1, 21) * 0.3,
                         np.zeros(21)], axis=-1).astype(np.float32)
               for i in range(30)]

    signing_norm = core.evaluate_clip(signing, flags, frames_decoded=30,
                                      normalizer=core.normalise_run)
    sliding_norm = core.evaluate_clip(sliding, flags, frames_decoded=30,
                                      normalizer=core.normalise_run)
    sliding_raw = core.evaluate_clip(sliding, flags, frames_decoded=30,
                                     normalizer=None)

    assert signing_norm.accepted is True, signing_norm.reason
    assert signing_norm.motion_energy >= core.MIN_MOTION_ENERGY
    # a hand that only translates is the same sign, whatever the window
    assert sliding_norm.motion_energy == pytest.approx(0.0, abs=1e-6)
    assert sliding_norm.accepted is False
    # and the raw path reports motion the normalised path correctly removes
    assert sliding_raw.motion_energy > 0.0


def test_static_clip_is_rejected_even_after_normalisation():
    same = fake_hand(0)
    frames = [same.copy() for _ in range(40)]
    rep = core.evaluate_clip(frames, [True] * 40, frames_decoded=40,
                             normalizer=core.normalise_run)
    assert rep.accepted is False
    assert "motion energy" in rep.reason


def test_zero_frame_fraction_is_reported():
    frames = [np.zeros((21, 3), dtype=np.float32) for _ in range(30)]
    rep = core.evaluate_clip(frames, [True] * 30, frames_decoded=30,
                             normalizer=core.normalise_run)
    assert rep.zero_frame_fraction == pytest.approx(1.0)
    assert rep.accepted is False


def test_evaluate_clip_rejects_window_that_is_mostly_rest():
    flags = [False] * 30 + [True] * 5
    frames = [fake_hand(i) for i in range(5)]
    rep = core.evaluate_clip(frames, flags, frames_decoded=35)
    assert rep.accepted is False
    assert "run is 5 frames" in rep.reason


def test_evaluate_clip_rejects_too_few_decoded_frames():
    rep = core.evaluate_clip([fake_hand()] * 30, [True] * 30, frames_decoded=10)
    assert rep.accepted is False
    assert "decoded 10 frames" in rep.reason


def test_evaluate_clip_rejects_static_sequence():
    """A hand that never moves is not a sign; motion energy must gate it."""
    same = fake_hand(0)
    frames = [same.copy() for _ in range(40)]
    rep = core.evaluate_clip(frames, [True] * 40, frames_decoded=40)
    assert rep.accepted is False
    assert "motion energy" in rep.reason


def test_evaluate_clip_detects_frame_flag_misalignment():
    frames = [fake_hand(i) for i in range(30)]
    flags = [True] * 40
    rep = core.evaluate_clip(frames, flags, frames_decoded=40)
    assert rep.accepted is False
    assert "misalignment" in rep.reason


def test_evaluate_clip_handles_empty_input():
    rep = core.evaluate_clip([], [], frames_decoded=0)
    assert rep.accepted is False
    assert rep.raw_detect_rate == 0.0


# ----------------------------------------------------- sequence validity -- #
def test_verify_sequence_accepts_valid():
    arr = np.random.default_rng(0).normal(size=(30, 63)).astype(np.float32)
    assert core.verify_sequence(arr) is None


@pytest.mark.parametrize("mutate,frag", [
    (lambda a: a[:, :10], "shape"),
    (lambda a: a.astype(np.float64), "dtype"),
    (lambda a: np.full((30, 63), np.nan, dtype=np.float32), "NaN"),
    (lambda a: np.zeros((30, 63), dtype=np.float32), "entirely zero"),
])
def test_verify_sequence_rejects(mutate, frag):
    arr = np.random.default_rng(0).normal(size=(30, 63)).astype(np.float32)
    reason = core.verify_sequence(mutate(arr))
    assert reason is not None and frag in reason


# ---------------------------------------------------------- motion energy -- #
def test_motion_energy_zero_for_static_and_positive_for_motion():
    static = np.zeros((30, 63), dtype=np.float32)
    assert core.motion_energy(static) == 0.0
    moving = np.cumsum(np.ones((30, 63), dtype=np.float32), axis=0)
    assert core.motion_energy(moving) > 0


def test_motion_energy_accepts_raw_3d_landmarks():
    """Regression: 3D input used to return 0.0 silently, which is
    indistinguishable from a static clip and rejects usable signs."""
    raw = np.random.default_rng(0).normal(size=(30, 21, 3)).astype(np.float32)
    assert core.motion_energy(raw) > 0.0
    flat = raw.reshape(30, 63)
    assert core.motion_energy(raw) == pytest.approx(core.motion_energy(flat), rel=1e-5)


def test_motion_energy_rejects_unsupported_shapes():
    with pytest.raises(ValueError):
        core.motion_energy(np.zeros((30, 40), dtype=np.float32))
    with pytest.raises(ValueError):
        core.motion_energy(np.zeros((30, 21), dtype=np.float32))


def test_motion_energy_needs_two_frames():
    assert core.motion_energy(np.zeros((1, 63), dtype=np.float32)) == 0.0
    assert core.motion_energy(np.zeros((1, 21, 3), dtype=np.float32)) == 0.0


# --------------------------------------------------------- normalization -- #
def test_normalise_run_matches_project_pipeline():
    run = [fake_hand(i) for i in range(45)]
    out = core.normalise_run(run)
    assert out.shape == (30, 63)
    assert out.dtype == np.float32
    assert core.verify_sequence(out) is None
    # wrist-relative: every frame starts at the wrist, so index 0,1,2 are ~0
    assert np.allclose(out[:, :3], 0.0, atol=1e-5)


def test_normalise_run_is_deterministic():
    run = [fake_hand(i) for i in range(45)]
    a = core.normalise_run(run)
    b = core.normalise_run([f.copy() for f in run])
    assert np.array_equal(a, b)


# ------------------------------------------------- real ffmpeg round trip -- #
@pytest.mark.skipif(not FFMPEG_BIN.is_file(), reason="ffmpeg not available")
def test_cut_frames_is_frame_exact(tmp_path):
    src = tmp_path / "src.mp4"
    # 60 distinct frames; colour encodes the frame index
    cmd = [str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
           "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=2",
           "-pix_fmt", "yuv420p", str(src)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)

    info = core.probe_video(src)
    assert info and info["frames"] > 50
    assert 20 < info["fps"] < 40

    out = tmp_path / "cut.mp4"
    ok, msg = core.cut_frames(src, 10, 19, out)
    assert ok, msg
    assert core.probe_video(out)["frames"] == 10


@pytest.mark.skipif(not FFMPEG_BIN.is_file(), reason="ffmpeg not available")
def test_cut_frames_rejects_backwards_range(tmp_path):
    ok, msg = core.cut_frames(tmp_path / "nope.mp4", 40, 10, tmp_path / "o.mp4")
    assert ok is False
    assert "invalid range" in msg


def test_probe_video_returns_empty_for_missing_file(tmp_path):
    assert core.probe_video(tmp_path / "absent.mp4") == {}


# ---------------------------------------------------- duplicate handling -- #
def test_sha1_detects_identical_bytes(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"hello")
    c = tmp_path / "c.bin"
    c.write_bytes(b"other")
    assert core.sha1_bytes(a.read_bytes()) == core.sha1_bytes(b.read_bytes())
    assert core.sha1_bytes(a.read_bytes()) != core.sha1_bytes(c.read_bytes())


# -------------------------------------------------------------- candidate -- #
def test_candidate_key_distinguishes_distinct_ranges():
    a = make_cand(frame_start=0, frame_end=10)
    b = make_cand(frame_start=0, frame_end=11)
    c = make_cand(gloss="HURT", frame_start=0, frame_end=10)
    assert len({a.key, b.key, c.key}) == 3


def test_candidate_span_is_inclusive():
    assert make_cand(frame_start=0, frame_end=0).span == 1
    assert make_cand(frame_start=5710, frame_end=5831).span == 122
