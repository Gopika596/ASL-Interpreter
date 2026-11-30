#!/usr/bin/env python
"""Experiment 5, Batch 1: the fetcher.

Consumes the approved Batch 1 plan (`batch1_plan.json` / `batch1_video_groups.json`)
and retrieves it: one download per distinct source video, then one re-encoded cut
per annotated window.

Nothing in this module runs unless you pass an execution flag. ``--dry-run`` is
the default and is **provably inert**: it creates no directory, writes no file,
opens no socket and starts no subprocess.

Why staging lives outside the dataset
-------------------------------------
Clips are staged under this batch directory, not under
``ml_pipeline/datasets/raw/msasl100/clips/``. Two reasons, both hard:

* ``processed/exp_100`` files are **hardlinks with link count 4** into
  ``processed/msasl100`` and ``processed/final100``. Writing into a shared
  dataset tree risks corrupting the frozen baseline the other experiments are
  measured against.
* Landing the clips in the dataset is a separate, separately authorised step.
  This milestone implements and preflights; it does not mutate data.

Every record reaches an explicit terminal state. Nothing is silently substituted,
relabelled, or dropped - not even a record whose output is already present, which
is reported as ``skipped_existing`` with its verification result rather than
being quietly skipped.

Terminal states
---------------
``downloaded``      whole source video retrieved and probed
``cut``             window re-encoded to its own clip
``verified``        clip exists, is non-empty, is playable, duration within tolerance
``skipped_existing``output already present and verified on entry (resume path)
``conflict_review`` output present but incomplete, corrupt or off-tolerance; left
                   untouched for a human, never overwritten
``failed``          retrieval or cut command returned non-zero
``rejected``        the record is not eligible (e.g. already on disk in the ledger)
``pending``         not attempted in this run (dry run, or a dependency failed)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment5.execution_mode import (  # noqa: E402
    add_execute_arguments, resolve_execute)

ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
PLAN_JSON = BATCH_DIR / "batch1_plan.json"
MANIFEST_JSON = BATCH_DIR / "batch1_manifest.json"

STAGING = BATCH_DIR / "staging"
LOG_DIR = BATCH_DIR / "logs"
FETCH_LOG = LOG_DIR / "retrieval_log.jsonl"
SUMMARY_JSON = LOG_DIR / "fetch_summary.json"

FFMPEG_DIR = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
FFMPEG = FFMPEG_DIR / "ffmpeg.exe"
FFPROBE = FFMPEG_DIR / "ffprobe.exe"

#: Duration verification tolerance.
#:
#: The cut is re-encoded with ``-ss``/``-to`` on decoded timestamps, so the only
#: expected error is frame quantisation, bounded by roughly one frame period.
#: The floor of 0.5 s covers the first/last frame boundary at very low frame
#: rates (the batch includes a 15 fps source, i.e. ~67 ms per frame, and 20 fps
#: sources); the relative term covers encoder rounding on long windows.
DURATION_TOL_ABS = 0.5
DURATION_TOL_REL = 0.15
DURATION_TOLERANCE_NOTE = (
    f"observed clip duration must satisfy |observed - requested| <= "
    f"max({DURATION_TOL_ABS}s, {DURATION_TOL_REL:.0%} x requested). The absolute "
    f"floor covers one-frame quantisation at the lowest source frame rate in "
    f"this batch; the relative term covers encoder rounding on long windows.")

MIN_CLIP_BYTES = 1024


# --------------------------------------------------------------------------- #
# Command construction (pure)                                                    #
# --------------------------------------------------------------------------- #
def normalized_url(url: str) -> str:
    """MS-ASL stores some YouTube URLs without a scheme."""
    u = (url or "").strip()
    if u and not u.lower().startswith(("http://", "https://")):
        u = "https://" + u
    return u


def staging_clip_path(record_id: str, class_dir: str) -> Path:
    """Where a cut is written during this milestone.

    Mirrors the dataset layout ``<split>/<CLASS>/<record_id>.mp4`` under the
    batch's staging root, so the eventual landing step is a pure directory move.
    """
    return STAGING / "clips" / "train" / class_dir / f"{record_id}.mp4"


def video_cache_path(video_id: str) -> Path:
    """Cached whole video. Outside the class tree so it is never mistaken for a clip."""
    return STAGING / "_video_cache" / f"{video_id}.mp4"


def ytdlp_cmd(url: str, out: Path) -> list:
    return [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", str(FFMPEG_DIR),
            normalized_url(url),
            "--format", "bv*[height<=480]+ba/b[height<=480]",
            "--merge-output-format", "mp4", "--no-playlist", "--no-part",
            "--no-warnings", "--socket-timeout", "60", "--retries", "1",
            "--fragment-retries", "1", "--quiet", "--output", str(out)]


def ffmpeg_cut_cmd(video: Path, start: float, end: float, out: Path) -> list:
    """Re-encode, never stream-copy.

    ``-c copy`` snaps to the nearest keyframe and would silently shift the
    annotated window; the metadata timestamps are used verbatim, with no
    frame-to-second conversion at an assumed fps.
    """
    return [str(FFMPEG), "-nostdin", "-y", "-ss", f"{start:.3f}", "-to",
            f"{end:.3f}", "-i", str(video), "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "23", str(out)]


def ffprobe_cmd(path: Path) -> list:
    return [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries",
            "stream=nb_read_frames,avg_frame_rate,width,height,duration",
            "-of", "json", str(path)]


def duration_tolerance(requested: float) -> float:
    return max(DURATION_TOL_ABS, DURATION_TOL_REL * abs(requested))


# --------------------------------------------------------------------------- #
# Jobs                                                                          #
# --------------------------------------------------------------------------- #
@dataclass
class VideoJob:
    video_id: str
    original_url: str
    normalized_url: str
    cache_path: str
    record_ids: list
    record_count: int


@dataclass
class CutJob:
    record_id: str
    selection_rank: int
    class_directory: str
    video_id: str
    start_time: float
    end_time: float
    duration_seconds: float
    dest_path: str
    intended_dataset_path: str
    intended_landmark_path: str
    source_video_original_url: str
    source_video_normalized_url: str


def build_jobs(plan: list) -> tuple:
    """Group the approved plan into one video job plus one cut job per record.

    Pure: no filesystem access, no network. Grouping is by video id and is
    deterministic, so a re-run produces byte-identical job ordering.
    """
    order = list(plan)
    groups = OrderedDict()
    for p in order:
        groups.setdefault(p["source_video_id"], []).append(p)

    videos, cuts = [], []
    for vid, members in groups.items():
        members = sorted(members, key=lambda m: m["selection_rank"])
        first = members[0]
        videos.append(VideoJob(
            video_id=vid,
            original_url=first["source_video_url"],
            normalized_url=normalized_url(first["source_video_url"]),
            cache_path=str(video_cache_path(vid)),
            record_ids=[m["record_id"] for m in members],
            record_count=len(members),
        ))
        for m in members:
            cuts.append(CutJob(
                record_id=m["record_id"],
                selection_rank=m["selection_rank"],
                class_directory=m["class_directory"],
                video_id=vid,
                start_time=float(m["start_time"]),
                end_time=float(m["end_time"]),
                duration_seconds=float(m["duration_seconds"]),
                dest_path=str(staging_clip_path(m["record_id"],
                                                m["class_directory"])),
                intended_dataset_path=m["intended_clip_path"],
                intended_landmark_path=m["intended_landmark_path"],
                source_video_original_url=m["source_video_url"],
                source_video_normalized_url=normalized_url(m["source_video_url"]),
            ))
    cuts.sort(key=lambda c: c.selection_rank)
    first_rank = {c.video_id: c.selection_rank for c in cuts}
    videos.sort(key=lambda v: first_rank[v.video_id])
    return videos, cuts


# --------------------------------------------------------------------------- #
# Verification                                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    exists: bool
    bytes: int = 0
    non_empty: bool = False
    playable: bool = False
    duration: float | None = None
    requested: float | None = None
    tolerance: float | None = None
    duration_ok: bool = False
    frames: int = 0
    width: int = 0
    height: int = 0
    reason: str | None = None

    @property
    def ok(self) -> bool:
        return self.exists and self.non_empty and self.playable and self.duration_ok


def _parse_rate(text: str | None) -> float:
    if not text or "/" not in text:
        return 0.0
    num, _, den = text.partition("/")
    try:
        n, d = float(num), float(den)
    except ValueError:
        return 0.0
    return n / d if d else 0.0


def probe(path: Path, runner) -> dict:
    """ffprobe a local file. Returns {} on any failure - the caller must treat
    an empty probe as *unplayable*, never as success."""
    pr = runner(ffprobe_cmd(path))
    if pr.returncode != 0 or not pr.stdout:
        return {}
    try:
        data = json.loads(pr.stdout)
    except json.JSONDecodeError:
        return {}
    streams = data.get("streams") or []
    return streams[0] if streams else {}


def verify_clip(path: Path, requested: float, runner) -> Verdict:
    """Existence, non-emptiness, playability and duration consistency.

    Fails closed: anything unmeasurable is a failure, not a pass. That matters
    because a partially written file still parses as JSON from ffprobe.
    """
    v = Verdict(exists=path.is_file(), requested=requested,
                tolerance=duration_tolerance(requested))
    if not v.exists:
        v.reason = "output file absent"
        return v
    v.bytes = path.stat().st_size
    v.non_empty = v.bytes >= MIN_CLIP_BYTES
    if not v.non_empty:
        v.reason = f"output is {v.bytes} bytes, below the {MIN_CLIP_BYTES} floor"
        return v
    st = probe(path, runner)
    if not st:
        v.reason = "ffprobe returned no video stream (unplayable)"
        return v
    try:
        v.width = int(st.get("width") or 0)
        v.height = int(st.get("height") or 0)
        v.frames = int(st.get("nb_read_frames") or 0)
        v.duration = float(st.get("duration") or 0.0)
    except (TypeError, ValueError):
        v.reason = "ffprobe stream fields unparseable"
        return v
    if v.width <= 0 or v.height <= 0 or v.frames <= 0 or v.duration <= 0:
        v.reason = (f"unplayable stream: {v.width}x{v.height}, {v.frames} frames, "
                    f"{v.duration}s")
        return v
    v.playable = True
    v.duration_ok = abs(v.duration - requested) <= v.tolerance
    if not v.duration_ok:
        v.reason = (f"duration {v.duration:.3f}s differs from requested "
                    f"{requested:.3f}s by more than the {v.tolerance:.3f}s "
                    f"tolerance")
    return v


# --------------------------------------------------------------------------- #
# Execution                                                                     #
# --------------------------------------------------------------------------- #
def default_runner(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def noop_runner(cmd: list):
    """Used by ``--dry-run``. Never touches the filesystem or the network."""
    return subprocess.CompletedProcess(cmd, 0, "", "")


def fetch(videos: list, cuts: list, *, execute: bool = False,
          runner=None, log=None) -> dict:
    """Drive the batch. ``execute=False`` is a pure dry run.

    Every record lands in exactly one terminal state, and the states partition
    the input, so ``sum(state counts) == len(cuts)`` is an invariant the caller
    can assert.
    """
    runner = runner or (default_runner if execute else noop_runner)
    events = log if log is not None else []
    video_state, record_state = {}, {}

    def emit(**kw):
        events.append(kw)

    if execute:
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    for v in videos:
        cache = Path(v.cache_path)
        if execute and cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES:
            video_state[v.video_id] = "downloaded"
            emit(kind="video", video_id=v.video_id, outcome="downloaded",
                 detail="already cached and non-empty", cached=True)
            continue
        if not execute:
            video_state[v.video_id] = "pending"
            emit(kind="video", video_id=v.video_id, outcome="pending",
                 original_url=v.original_url, normalized_url=v.normalized_url,
                 command=" ".join(ytdlp_cmd(v.original_url, cache)),
                 detail="dry run: no command executed")
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        pr = runner(ytdlp_cmd(v.original_url, cache))
        ok = cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES
        video_state[v.video_id] = "downloaded" if ok else "failed"
        emit(kind="video", video_id=v.video_id,
             outcome="downloaded" if ok else "failed",
             original_url=v.original_url, normalized_url=v.normalized_url,
             returncode=pr.returncode,
             bytes=cache.stat().st_size if cache.is_file() else 0,
             stderr_tail=(pr.stderr or "")[-400:],
             detail="whole video retrieved" if ok else "download did not yield a file")

    for c in cuts:
        dest = Path(c.dest_path)
        # Resume path: an existing output is verified, never overwritten.
        if dest.is_file():
            verdict = verify_clip(dest, c.duration_seconds, runner) if execute \
                else Verdict(exists=True, bytes=dest.stat().st_size,
                             non_empty=dest.stat().st_size >= MIN_CLIP_BYTES,
                             reason="dry run: not probed")
            if verdict.ok:
                record_state[c.record_id] = "skipped_existing"
                emit(kind="record", record_id=c.record_id, outcome="skipped_existing",
                     selection_rank=c.selection_rank, class_directory=c.class_directory,
                     video_id=c.video_id, bytes=verdict.bytes,
                     detail="output already present and verified; preserved")
            else:
                record_state[c.record_id] = "conflict_review"
                emit(kind="record", record_id=c.record_id, outcome="conflict_review",
                     selection_rank=c.selection_rank, class_directory=c.class_directory,
                     video_id=c.video_id, bytes=verdict.bytes,
                     reason=verdict.reason,
                     detail="existing output failed verification; left untouched "
                            "for human review, not overwritten")
            continue

        vs = video_state.get(c.video_id)
        if not execute:
            record_state[c.record_id] = "pending"
            emit(kind="record", record_id=c.record_id, outcome="pending",
                 selection_rank=c.selection_rank, class_directory=c.class_directory,
                 video_id=c.video_id,
                 command=" ".join(ffmpeg_cut_cmd(Path(f"VIDEO:{c.video_id}"),
                                                 c.start_time, c.end_time, dest)),
                 detail="dry run: no command executed")
            continue
        if vs != "downloaded":
            record_state[c.record_id] = "pending"
            emit(kind="record", record_id=c.record_id, outcome="pending",
                 selection_rank=c.selection_rank, class_directory=c.class_directory,
                 video_id=c.video_id,
                 detail=f"source video state is {vs!r}; cut not attempted")
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        pr = runner(ffmpeg_cut_cmd(Path(videos_by_id(videos, c.video_id).cache_path),
                                   c.start_time, c.end_time, dest))
        verdict = verify_clip(dest, c.duration_seconds, runner)
        if verdict.ok:
            record_state[c.record_id] = "cut"
            emit(kind="record", record_id=c.record_id, outcome="cut",
                 selection_rank=c.selection_rank, class_directory=c.class_directory,
                 video_id=c.video_id, bytes=verdict.bytes,
                 duration=verdict.duration, frames=verdict.frames,
                 width=verdict.width, height=verdict.height,
                 detail="window re-encoded and verified")
        elif dest.is_file():
            record_state[c.record_id] = "conflict_review"
            emit(kind="record", record_id=c.record_id, outcome="conflict_review",
                 selection_rank=c.selection_rank, class_directory=c.class_directory,
                 video_id=c.video_id, bytes=verdict.bytes, reason=verdict.reason,
                 detail="cut produced an unacceptable file; left for review")
        else:
            record_state[c.record_id] = "failed"
            emit(kind="record", record_id=c.record_id, outcome="failed",
                 selection_rank=c.selection_rank, class_directory=c.class_directory,
                 video_id=c.video_id, returncode=pr.returncode,
                 stderr_tail=(pr.stderr or "")[-400:],
                 detail="cut command produced no output file")

    return {
        "executed": execute,
        "video_state": video_state,
        "record_state": record_state,
        "events": events,
        "video_counts": dict(sorted(Counter(video_state.values()).items())),
        "record_counts": dict(sorted(Counter(record_state.values()).items())),
    }


def videos_by_id(videos: list, vid: str) -> VideoJob:
    for v in videos:
        if v.video_id == vid:
            return v
    raise KeyError(vid)


# --------------------------------------------------------------------------- #
# Entry point                                                                   #
# --------------------------------------------------------------------------- #
def load_plan() -> list:
    if not PLAN_JSON.is_file():
        raise SystemExit(f"approved plan not found: {PLAN_JSON}")
    return json.loads(PLAN_JSON.read_text(encoding="utf-8"))


def write_log(events: list) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(FETCH_LOG, "a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_execute_arguments(ap, "download videos and cut windows")
    args = ap.parse_args()
    execute, _ = resolve_execute(sys.argv[1:])

    plan = load_plan()
    videos, cuts = build_jobs(plan)

    print("EXPERIMENT 5  Batch 1 fetcher", flush=True)
    print(f"  plan     : {rel(PLAN_JSON)} ({len(plan)} records)", flush=True)
    print(f"  videos   : {len(videos)} unique downloads", flush=True)
    print(f"  cuts     : {len(cuts)} windows", flush=True)
    print(f"  staging  : {rel(STAGING)}", flush=True)
    print(f"  tolerance: {DURATION_TOLERANCE_NOTE}", flush=True)
    print(f"\n  MODE: {'EXECUTE' if execute else 'DRY RUN'}"
          f"{'' if execute else ' - no directories, files, network or subprocess'}",
          flush=True)

    result = fetch(videos, cuts, execute=execute)

    if execute:
        write_log(result["events"])
        summary = {
            "executed": True,
            "plan_source": rel(PLAN_JSON),
            "staging_root": rel(STAGING),
            "videos": len(videos),
            "cuts": len(cuts),
            "video_counts": result["video_counts"],
            "record_counts": result["record_counts"],
            "records_total": len(cuts),
            "states_partition_records":
                sum(result["record_counts"].values()) == len(cuts),
            "duration_tolerance": {
                "absolute_seconds": DURATION_TOL_ABS,
                "relative": DURATION_TOL_REL,
                "note": DURATION_TOLERANCE_NOTE,
            },
            "record_state": dict(sorted(result["record_state"].items())),
            "dataset_paths_intended_only": True,
            "dataset_files_written": 0,
            "landmark_files_written": 0,
        }
        SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n  video outcomes : {result['video_counts']}")
        print(f"  record outcomes: {result['record_counts']}")
        print(f"  states partition all records: {summary['states_partition_records']}")
        print(f"\nlog: {rel(FETCH_LOG)}\nsummary: {rel(SUMMARY_JSON)}")
    else:
        for e in result["events"]:
            if e["kind"] == "video":
                print(f"  [video] {e['video_id']:>14}  {e['outcome']}")
                print(f"           url(orig)  {e.get('original_url')}")
                print(f"           url(norm)  {e.get('normalized_url')}")
                print(f"           $ {e.get('command','')}")
            else:
                print(f"  [record] {e['record_id']}  {e['outcome']}"
                      f"  ({e.get('class_directory')})")
                print(f"           -> {e.get('command', '')}")
        print(f"\nDRY RUN COMPLETE - nothing created, downloaded, cut or modified")
    return 0


def rel(p) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


if __name__ == "__main__":
    raise SystemExit(main())