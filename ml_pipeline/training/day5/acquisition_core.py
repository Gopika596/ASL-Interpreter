#!/usr/bin/env python
"""Day 5 acquisition core: pure, testable logic separated from I/O.

Everything in this module is either a pure function or a thin, injectable
wrapper around an external binary, so the correctness properties that matter
(frame-index -> timestamp conversion, hand-run trimming, quality gating,
duplicate rejection) can be unit tested without touching the network.

The Day 4 pipeline proved that `yt-dlp --download-sections *A-B` interprets A
and B as SECONDS while the WLASL metadata stores FRAME indices. Passing frames
there requests a window far past the end of the video and yields a few KB of
undecodable media. This module keeps the conversion explicit and testable.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FFMPEG_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
FFMPEG_BIN = FFMPEG_DIR / "ffmpeg.exe"
FFPROBE_BIN = FFMPEG_DIR / "ffprobe.exe"

# ---------------------------------------------------------------- gates ---- #
MIN_FRAMES_RAW = 15      # decoded frames in the annotated window
MIN_RUN_FRAMES = 20      # contiguous hand-present frames we will keep
MIN_MOTION_ENERGY = 0.02 # mean per-frame landmark displacement
MIN_SEQ_FRAMES = 30      # output length
SEQ_FEATURES = 63        # 21 landmarks x (x,y,z)
MAX_FPS = 60.0
MIN_FPS = 5.0


# ------------------------------------------------------------- data model -- #
@dataclass(frozen=True)
class Candidate:
    gloss: str
    url: str
    video_id: str
    frame_start: int
    frame_end: int
    source: str
    signer_id: int | None
    split: str | None = None
    instance_id: int | None = None
    origin: str = ""
    msaasl_train: int = 0
    msaasl_val: int = 0
    msaasl_test: int = 0
    msaasl_total: int = 0

    @property
    def span(self) -> int:
        return max(0, self.frame_end - self.frame_start + 1)

    @property
    def key(self) -> tuple:
        return (self.gloss, self.video_id, self.frame_start, self.frame_end)


@dataclass
class QualityReport:
    """Outcome of the automated gates for one clip."""
    frames_decoded: int = 0
    frames_with_hand: int = 0
    raw_detect_rate: float = 0.0
    run_frames: tuple[int, int] | None = None
    run_length: int = 0
    motion_energy: float = 0.0
    zero_frame_fraction: float = 0.0
    mean_hand_bbox_width: float = 0.0
    accepted: bool = False
    reason: str = ""


# ------------------------------------------------------- pure functions ---- #
def frames_to_seconds(frame_index: int, fps: float) -> float:
    """Convert a 0-based frame index to its start time in seconds.

    The exclusive end is `frame_index + 1` frames later, which is the smallest
    window that still contains the whole final frame.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return frame_index / fps


def section_string(cand: Candidate, fps: float) -> str:
    """yt-dlp --download-sections argument for a frame-indexed candidate.

    End time is derived from frame_end + 1 because yt-dlp's end is exclusive.
    """
    start = frames_to_seconds(cand.frame_start, fps)
    end = frames_to_seconds(cand.frame_end + 1, fps)
    if end <= start:
        raise ValueError(
            f"degenerate window for {cand.gloss}: {cand.frame_start}-{cand.frame_end}")
    return f"*{start:.3f}-{end:.3f}"


def window_within_video(cand: Candidate, video_frames: int) -> bool:
    """True when the annotated window is fully inside a video of this length."""
    return video_frames > 0 and cand.frame_start >= 0 and cand.frame_end < video_frames


def longest_true_run(flags: list[bool]) -> tuple[int, int, int]:
    """Longest run of True as (start_index, end_index, length); (0, -1, 0) if none."""
    best_start = best_len = -1
    best_end = -1
    cur_start = cur_len = -1
    for i, v in enumerate(flags):
        if v:
            if cur_len == -1:
                cur_start, cur_len = i, 1
            else:
                cur_len += 1
            if cur_len > best_len:
                best_start, best_len, best_end = cur_start, cur_len, i
        else:
            cur_start = cur_len = -1
    if best_len == -1:
        return 0, -1, 0
    return best_start, best_end, best_len


def motion_energy(seq: np.ndarray) -> float:
    """Mean per-frame landmark displacement.

    Accepts raw ``(T, 21, 3)`` landmarks or a normalised ``(T, 63)`` sequence.
    Any other shape raises, because a silent 0.0 here would be indistinguishable
    from a genuinely static clip and would reject a usable sign.
    """
    seq = np.asarray(seq, dtype=np.float64)
    if seq.ndim == 3 and seq.shape[-1] == 3:
        pts = seq
    elif seq.ndim == 2 and seq.shape[1] == SEQ_FEATURES:
        pts = seq.reshape(seq.shape[0], seq.shape[1] // 3, 3)
    else:
        raise ValueError(
            f"expected (T,21,3) or (T,{SEQ_FEATURES}), got {seq.shape}")
    if pts.shape[0] < 2:
        return 0.0
    d = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
    return float(d.mean())


def detected_indices(flags: list[bool], start: int, length: int) -> tuple[int, int] | None:
    """Map a run of decoded-frame indices onto the hand-only frame list.

    `frames` passed to evaluate_clip contains ONLY the frames where a hand was
    found, so decoded index and landmark index are different coordinate
    systems. Slicing `frames[run_start:run_start+run_len]` silently reads the
    wrong landmarks whenever the window opens with rest frames.
    """
    if start < 0 or length <= 0 or start + length > len(flags):
        return None
    base = sum(1 for v in flags[:start] if v)
    return base, base + length


def evaluate_clip(
    frames: list[np.ndarray],
    flags: list[bool],
    frames_decoded: int,
    min_run: int = MIN_RUN_FRAMES,
    min_motion: float = MIN_MOTION_ENERGY,
    normalizer=None,
) -> QualityReport:
    """Apply the automated quality gates to one decoded clip.

    `frames` holds (21, 3) landmarks for every frame where a hand was found;
    `flags` marks, per decoded frame, whether a hand was found.

    Motion energy is measured on the NORMALISED (wrist-centred, palm-scaled)
    sequence, which is the scale the threshold was calibrated on. Measuring it
    on raw image-normalised landmarks understates motion by more than an order
    of magnitude and rejects every real sign.
    """
    rep = QualityReport(frames_decoded=frames_decoded,
                        frames_with_hand=int(sum(flags)),
                        raw_detect_rate=round(sum(flags) / frames_decoded, 4)
                        if frames_decoded else 0.0)
    if frames_decoded < MIN_FRAMES_RAW:
        rep.reason = f"decoded {frames_decoded} frames < {MIN_FRAMES_RAW}"
        return rep

    s, e, n = longest_true_run(flags)
    if n < min_run:
        rep.reason = (f"longest hand-present run is {n} frames < {min_run} "
                      f"(annotated window is mostly rest)")
        return rep
    rep.run_frames = (s, e)
    rep.run_length = n

    span = detected_indices(flags, s, n)
    if span is None:
        rep.reason = "run lies outside the decoded frame list"
        return rep
    lo, hi = span
    if hi > len(frames):
        rep.reason = ("frame/run misalignment: run needs landmarks "
                      f"{lo}-{hi} but only {len(frames)} were captured")
        return rep
    run = frames[lo:hi]
    if len(run) != n:
        rep.reason = ("frame/run misalignment: run span and landmark count "
                      f"disagree ({len(run)} vs {n})")
        return rep

    if normalizer is not None:
        seq = normalizer(run)
        rep.motion_energy = round(motion_energy(seq), 5)
        rep.zero_frame_fraction = round(float(np.mean(np.all(seq == 0, axis=-1))), 4)
    else:
        idx = np.linspace(0, n - 1, MIN_SEQ_FRAMES).round().astype(int)
        rep.motion_energy = round(motion_energy(np.stack([run[i] for i in idx])), 5)
    rep.mean_hand_bbox_width = round(float(np.mean([
        run[i][:, 0].max() - run[i][:, 0].min() for i in range(len(run))])), 4)

    if rep.motion_energy < min_motion:
        rep.reason = f"motion energy {rep.motion_energy} < {min_motion}"
        return rep

    rep.accepted = True
    rep.reason = "accepted"
    return rep


def verify_sequence(arr: np.ndarray) -> str | None:
    """Return None if the array is a valid sequence, else a rejection reason."""
    if arr.shape != (MIN_SEQ_FRAMES, SEQ_FEATURES):
        return f"shape {arr.shape} != ({MIN_SEQ_FRAMES}, {SEQ_FEATURES})"
    if arr.dtype != np.float32:
        return f"dtype {arr.dtype} != float32"
    if not np.all(np.isfinite(arr)):
        return "contains NaN or Inf"
    if np.allclose(arr, 0.0):
        return "entirely zero (no hand was ever detected)"
    return None


def sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def normalise_run(run: list[np.ndarray]) -> np.ndarray:
    """Resample a hand-present run to (30, 63) using the project pipeline.

    Imported lazily so unit tests of the pure logic do not pull in TensorFlow.
    """
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    idx = np.linspace(0, len(run) - 1, MIN_SEQ_FRAMES).round().astype(int)
    seq = np.stack([run[i] for i in idx])
    return pad_sequence(normalize_sequence(seq), max_len=MIN_SEQ_FRAMES).astype(np.float32)


# ------------------------------------------------------ external binaries -- #
def probe_video(path: Path) -> dict:
    """Frame count, fps and resolution of a local video. {} on any failure."""
    if not FFPROBE_BIN.is_file() or not Path(path).is_file():
        return {}
    try:
        p = subprocess.run(
            [str(FFPROBE_BIN), "-v", "error", "-select_streams", "v:0",
             "-count_frames", "-show_entries",
             "stream=nb_read_frames,avg_frame_rate,width,height",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=300)
        st = json.loads(p.stdout)["streams"][0]
        num, den = (st.get("avg_frame_rate") or "0/1").split("/")
        fps = float(num) / float(den) if float(den) else 0.0
        frames = int(st.get("nb_read_frames") or 0)
        if not (MIN_FPS <= fps <= MAX_FPS) or frames <= 0:
            return {}
        return {"frames": frames, "fps": round(fps, 3),
                "width": st.get("width"), "height": st.get("height")}
    except Exception:  # noqa: BLE001
        return {}


def cut_frames(src: Path, start: int, end: int, out: Path) -> tuple[bool, str]:
    """Cut the inclusive frame range [start, end] to *out*. Frame-exact."""
    if end < start:
        return False, f"invalid range {start}-{end}"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    vf = f"select=between(n\\,{start}\\,{end})"
    cmd = [str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(src), "-vf", vf, "-fps_mode", "passthrough", "-an", str(out)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timeout"
    if not out.exists() or out.stat().st_size < 1024:
        msg = (p.stderr or "ffmpeg produced no output").strip().splitlines()
        return False, (msg[-1][:140] if msg else "ffmpeg produced no output")
    return True, f"cut {out.stat().st_size}B"


def candidate_to_dict(c: Candidate) -> dict:
    d = asdict(c)
    d["span"] = c.span
    return d
