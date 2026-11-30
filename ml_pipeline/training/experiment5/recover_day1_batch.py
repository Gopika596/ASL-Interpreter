#!/usr/bin/env python
"""Day 1, Phase 1: official MS-ASL TRAIN record recovery."""
from __future__ import annotations

import json, os, subprocess, sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
ROOT = Path(__file__).resolve().parents[3]


BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
STAGING = BATCH_DIR / "staging"
LOG_DIR = BATCH_DIR / "logs"
DAY1_LOG = LOG_DIR / "day1_recovery_log.jsonl"
DAY1_SUMMARY = LOG_DIR / "day1_recovery_summary.json"
DAY1_PLAN = BATCH_DIR / "day1_200_plan.json"
DAY1_GROUPS = BATCH_DIR / "day1_200_video_groups.json"
LEDGER = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
RECOVERY_QUEUE = LEDGER / "recovery_queue.json"
BATCH1_PLAN_PATH = BATCH_DIR / "batch1_plan.json"
DEAD_URLS = ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips" / "dead_urls.json"
FFMPEG_DIR = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
FFMPEG = FFMPEG_DIR / "ffmpeg.exe"
FFPROBE = FFMPEG_DIR / "ffprobe.exe"
DURATION_TOL_ABS = 0.5
DURATION_TOL_REL = 0.15
MIN_CLIP_BYTES = 1024
BATCH_TARGET = 200
SOCKET_TIMEOUT = 30
DL_TIMEOUT_SECONDS = 300
CUT_TIMEOUT_SECONDS = 120
BATCH_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


def normalized_url(url):
    u = (url or "").strip()
    if u and not u.lower().startswith(("http://", "https://")):
        u = "https://" + u
    return u


def ytdlp_cmd(url, out):
    return [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", str(FFMPEG_DIR),
            normalized_url(url), "--format", "bv*[height<=480]+ba/b[height<=480]",
            "--merge-output-format", "mp4", "--no-playlist", "--no-part",
            "--no-warnings", "--socket-timeout", str(SOCKET_TIMEOUT),
            "--retries", "1", "--fragment-retries", "1", "--quiet", "--output", str(out)]


def ffmpeg_cut_cmd(video, start, end, out):
    return [str(FFMPEG), "-nostdin", "-y", "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", video, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", out]


def ffprobe_cmd(path):
    return [str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames,avg_frame_rate,width,height,duration",
            "-of", "json", str(path)]


def duration_tolerance(requested):
    return max(DURATION_TOL_ABS, DURATION_TOL_REL * abs(requested))


def duration_tolerance(requested):
    return max(DURATION_TOL_ABS, DURATION_TOL_REL * abs(requested))


@dataclass
class Verdict:
    exists: bool = False
    bytes_val: int = 0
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
    def ok(self):
        return self.exists and self.non_empty and self.playable and self.duration_ok


def verify_clip(path, requested):
    v = Verdict(exists=path.is_file(), requested=requested,
                tolerance=duration_tolerance(requested))
    if not v.exists:
        v.reason = "output file absent"
        return v
    v.bytes_val = path.stat().st_size
    v.non_empty = v.bytes_val >= MIN_CLIP_BYTES
    if not v.non_empty:
        v.reason = f"output is {v.bytes_val} bytes, below {MIN_CLIP_BYTES} floor"
        return v
    try:
        pr = subprocess.run(ffprobe_cmd(path), capture_output=True, text=True, timeout=60)
    except Exception as e:
        v.reason = f"ffprobe error: {e}"
        return v
    if pr.returncode != 0 or not pr.stdout:
        v.reason = "ffprobe returned no video stream (unplayable)"
        return v
    try:
        data = json.loads(pr.stdout)
    except json.JSONDecodeError:
        v.reason = "ffprobe JSON unparseable"
        return v
    streams = data.get("streams") or []
    st = streams[0] if streams else {}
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
        v.reason = (f"unplayable stream: {v.width}x{v.height}, "
                    f"{v.frames} frames, {v.duration}s")
        return v
    v.playable = True
    v.duration_ok = abs(v.duration - requested) <= v.tolerance
    if not v.duration_ok:
        v.reason = (f"duration {v.duration:.3f}s differs from requested "
                    f"{requested:.3f}s by more than {v.tolerance:.3f}s")
    return v


@dataclass
class Record:
    record_id: str
    class_directory: str
    gloss: str
    priority_tier: int
    priority_rank: int
    signer_id: int | None
    source_video_id: str
    source_video_url: str
    start_time: float
    end_time: float
    duration_seconds: float
    intended_clip_path: str
    intended_landmark_path: str
    available_records_in_class: int
    available_signers_in_class: int
    extracted_files_in_class: int


def load_selection():
    q = json.loads(RECOVERY_QUEUE.read_text(encoding="utf-8"))
    dead = set(x for x in json.loads(DEAD_URLS.read_text())
               if isinstance(x, str) and x.startswith("train_"))
    b1 = {r["record_id"] for r in json.loads(BATCH1_PLAN_PATH.read_text())}
    staged = set()
    for root, _, files in os.walk(STAGING / "clips"):
        for f in files:
            if f.endswith(".mp4"):
                staged.add(f[:-4])
    records = []
    for r in q:
        rid = r["record_id"]
        if rid in dead or rid in b1 or rid in staged:
            continue
        if not rid.startswith("train_"):
            continue
        records.append(Record(
            record_id=rid, class_directory=r["class_directory"],
            gloss=r["gloss"], priority_tier=int(r["priority_tier"]),
            priority_rank=int(r["priority_rank"]),
            signer_id=int(r["signer_id"]) if r.get("signer_id") not in (None, "") else None,
            source_video_id=r["source_video_id"], source_video_url=r["source_video_url"],
            start_time=float(r["start_time"]), end_time=float(r["end_time"]),
            duration_seconds=float(r["duration_seconds"]),
            intended_clip_path=f"ml_pipeline/datasets/raw/msasl100/clips/train/{r['class_directory']}/{rid}.mp4",
            intended_landmark_path=f"ml_pipeline/datasets/processed/exp_100/train/official/{r['class_directory']}/{rid}.npy",
            available_records_in_class=int(r["available_records_in_class"]),
            available_signers_in_class=int(r["available_signers_in_class"]),
            extracted_files_in_class=int(r["extracted_files_in_class"]),
        ))
    return records[:BATCH_TARGET]


def video_cache_path(video_id):
    return STAGING / "clips" / "_video_cache" / f"{video_id}.mp4"


def staging_clip_path(record_id, class_dir):
    return STAGING / "clips" / "train" / class_dir / f"{record_id}.mp4"


def build_video_groups(records):
    """Group records by source_video_id, assign priority. Write DAY1_GROUPS.json."""
    groups = OrderedDict()
    for r in records:
        if r.source_video_id not in groups:
            groups[r.source_video_id] = {
                "video_id": r.source_video_id,
                "original_url": r.source_video_url,
                "normalized_url": normalized_url(r.source_video_url),
                "cache_path": str(video_cache_path(r.source_video_id)),
                "record_ids": [],
                "record_count": 0,
            }
        groups[r.source_video_id]["record_ids"].append(r.record_id)
        groups[r.source_video_id]["record_count"] += 1
    video_list = [v for v in groups.values()]
    # Sort by priority rank of the first record in each group
    rank_map = {r.record_id: r.priority_rank for r in records}
    video_list.sort(key=lambda v: rank_map.get(v["record_ids"][0], 0))
    DAY1_GROUPS.write_text(json.dumps(video_list, indent=2), encoding="utf-8")
    return video_list


def write_plan(records, videos):
    """Write DAY1_200_plan.json with record details."""
    plan = []
    rank_by_video = {v["video_id"]: i for i, v in enumerate(videos)}
    for r in records:
        plan.append({
            "selection_rank": r.priority_rank,
            "source_priority_rank": rank_by_video.get(r.source_video_id, 0),
            "priority_tier": r.priority_tier,
            "record_id": r.record_id,
            "class_directory": r.class_directory,
            "gloss": r.gloss,
            "source_video_id": r.source_video_id,
            "source_video_url": r.source_video_url,
            "start_time": r.start_time,
            "end_time": r.end_time,
            "duration_seconds": r.duration_seconds,
            "intended_clip_path": r.intended_clip_path,
            "intended_landmark_path": r.intended_landmark_path,
        })
    DAY1_PLAN.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def execute_day1(records, video_groups, execute):
    """Download videos and cut clips. Returns result dict."""
    events = []
    video_state = {}
    record_state = {}

    def emit(**kw):
        kw.setdefault("ts", __import__("datetime").datetime.utcnow().isoformat() + "Z")
        events.append(kw)

    videos_by_id = {v["video_id"]: v for v in video_groups}

    # --- Download phase ---
    for v in video_groups:
        cache = Path(v["cache_path"])
        if cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES:
            video_state[v["video_id"]] = "downloaded"
            emit(kind="video", video_id=v["video_id"], outcome="downloaded",
                 detail="already cached", cached=True)
            continue
        if not execute:
            video_state[v["video_id"]] = "pending"
            emit(kind="video", video_id=v["video_id"], outcome="pending",
                 original_url=v["original_url"], normalized_url=v["normalized_url"],
                 command=" ".join(ytdlp_cmd(v["original_url"], cache)),
                 detail="dry run: no command executed")
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        cmd = ytdlp_cmd(v["original_url"], cache)
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=DL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            video_state[v["video_id"]] = "failed"
            emit(kind="video", video_id=v["video_id"], outcome="failed",
                 detail="yt-dlp timed out", timed_out=True)
            continue
        ok = cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES
        video_state[v["video_id"]] = "downloaded" if ok else "failed"
        emit(kind="video", video_id=v["video_id"],
             outcome="downloaded" if ok else "failed",
             returncode=pr.returncode,
             bytes=cache.stat().st_size if cache.is_file() else 0,
             stderr_tail=(pr.stderr or "")[-400:],
             detail="whole video retrieved" if ok else "download did not yield a file")

    for r in records:
        dest = staging_clip_path(r.record_id, r.class_directory)
        if dest.is_file():
            verdict = verify_clip(dest, r.duration_seconds) if execute \
                else Verdict(exists=True, bytes_val=dest.stat().st_size,
                             non_empty=dest.stat().st_size >= MIN_CLIP_BYTES,
                             reason="dry run: not probed")
            if verdict.ok:
                record_state[r.record_id] = "skipped_existing"
                emit(kind="record", record_id=r.record_id, outcome="skipped_existing",
                     class_directory=r.class_directory, video_id=r.source_video_id,
                     bytes=verdict.bytes_val,
                     detail="output already present and verified; preserved")
            else:
                record_state[r.record_id] = "conflict_review"
                emit(kind="record", record_id=r.record_id, outcome="conflict_review",
                     class_directory=r.class_directory, video_id=r.source_video_id,
                     bytes=verdict.bytes_val, reason=verdict.reason,
                     detail="existing output failed verification; left for review")
            continue

        vs = video_state.get(r.source_video_id)
        if not execute:
            record_state[r.record_id] = "pending"
            emit(kind="record", record_id=r.record_id, outcome="pending",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 command=" ".join(ffmpeg_cut_cmd(videos_by_id[r.source_video_id]["cache_path"],
                                          r.start_time, r.end_time, str(dest))),
                 detail="dry run: no command executed")
            continue
        if vs != "downloaded":
            record_state[r.record_id] = "pending"
            emit(kind="record", record_id=r.record_id, outcome="pending",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 detail=f"source video state is {vs!r}; cut not attempted")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        vj = videos_by_id[r.source_video_id]
        cmd = ffmpeg_cut_cmd(vj["cache_path"], r.start_time, r.end_time, str(dest))
        try:
            pr = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=CUT_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            record_state[r.record_id] = "failed"
            emit(kind="record", record_id=r.record_id, outcome="failed",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 detail="ffmpeg cut timed out", timed_out=True)
            continue
        verdict = verify_clip(dest, r.duration_seconds)
        if verdict.ok:
            record_state[r.record_id] = "cut"
            emit(kind="record", record_id=r.record_id, outcome="cut",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 bytes=verdict.bytes_val, duration=verdict.duration,
                 frames=verdict.frames, width=verdict.width, height=verdict.height,
                 detail="window re-encoded and verified")
        elif dest.is_file():
            record_state[r.record_id] = "conflict_review"
            emit(kind="record", record_id=r.record_id, outcome="conflict_review",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 bytes=verdict.bytes_val, reason=verdict.reason,
                 detail="cut produced an unacceptable file; left for review")
        else:
            record_state[r.record_id] = "failed"
            emit(kind="record", record_id=r.record_id, outcome="failed",
                 class_directory=r.class_directory, video_id=r.source_video_id,
                 returncode=pr.returncode,
                 stderr_tail=(pr.stderr or "")[-400:],
                 detail="cut command produced no output file")

    vc = dict(sorted(Counter(video_state.values()).items()))
    rc = dict(sorted(Counter(record_state.values()).items()))
    return {"executed": execute, "video_state": video_state,
            "record_state": record_state, "events": events,
            "video_counts": vc, "record_counts": rc,
            "videos_total": len(video_groups),
            "records_total": len(records)}


def build_summary(result, records, videos):
    """Build the day-1 recovery summary dict."""
    return {
        "executed": result["executed"],
        "records_total": len(records),
        "videos_total": len(videos),
        "video_outcomes": result["video_counts"],
        "record_outcomes": result["record_counts"],
        "states_partition_records":
            sum(result["record_counts"].values()) == len(records),
        "video_ids": [v["video_id"] for v in videos],
        "record_ids": [r.record_id for r in records],
        "duration_tolerance": {
            "absolute_seconds": DURATION_TOL_ABS,
            "relative": DURATION_TOL_REL,
        },
        "timestamp": __import__("datetime").datetime.utcnow().isoformat() + "Z",
    }


def write_log(events):
    with open(DAY1_LOG, "a", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    parser = __import__("argparse").ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--execute", action="store_true",
                        help="actually download and cut (default is dry run)")
    parser.add_argument("--dry-run", action="store_true", default=False,
                        help="force dry run")
    args = parser.parse_args()
    execute = bool(args.execute and not args.dry_run)

    records = load_selection()
    if not records:
        print("No eligible records for Day 1 recovery.")
        return 0
    videos = build_video_groups(records)
    write_plan(records, videos)
    print(f"Day 1 recovery: {len(records)} records, {len(videos)} videos")
    print(f"Plan: {DAY1_PLAN}")
    print(f"Groups: {DAY1_GROUPS}")
    mode = "EXECUTE" if execute else "DRY RUN"
    print(f"Mode: {mode}")
    print(f"Staging: {STAGING}")
    print()

    result = execute_day1(records, videos, execute)

    for e in result["events"]:
        if e["kind"] == "video":
            vid = e["video_id"]
            out = e["outcome"]
            print(f"  [video] {vid:>14}  {out}")
            if not execute and e.get("command"):
                cmd = e["command"]
                print(f"           $ {cmd}")
        else:
            rid = e["record_id"]
            out = e["outcome"]
            print(f"  [record] {rid}  {out}")
            if not execute and e.get("command"):
                cmd = e["command"]
                print(f"           -> {cmd}")
    if execute:
        write_log(result["events"])
        summary = build_summary(result, records, videos)
        DAY1_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print()
        vc = result["video_counts"]
        rc = result["record_counts"]
        print(f"  video outcomes : {vc}")
        print(f"  record outcomes: {rc}")
        print(f"  states partition: {summary['states_partition_records']}")
        print(f"  log:     {DAY1_LOG}")
        print(f"  summary: {DAY1_SUMMARY}")
    else:
        print()
        print("DRY RUN COMPLETE - nothing downloaded or cut")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
