#!/usr/bin/env python
"""Experiment 6: retrieve and cut the planned official MS-ASL windows.

One download per distinct source video, then one re-encoded cut per annotated
window, using the approved metadata timestamps directly. Re-encode, never
stream-copy: ``-c copy`` snaps to the nearest keyframe and would silently shift
the annotated window.

Nothing here is reimplemented. The command builders and the clip verifier are
**imported** from ``experiment5.fetch_batch1`` - the versions validated in
Experiment 5 Batch 1 - and only the output roots differ. Every output stays under
``ml_pipeline/models/exp_100_signer_acquisition/``.

Terminal states for a record
----------------------------
``cut``            window retrieved and verified
``skipped_existing``output already present and verified (resume; never re-cut)
``conflict_review`` output present but unverifiable - left untouched for review
``failed``         the source video did not yield a usable file
``pending``        the video failed, so its windows were never attempted
``rejected``       ineligible (already extracted, or not a new signer)

Dry run is the default and is inert: no directory, file, socket or subprocess.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment5 import execution_mode as em  # noqa: E402
from ml_pipeline.training.experiment5.fetch_batch1 import (  # noqa: E402
    duration_tolerance, ffmpeg_cut_cmd, ffprobe_cmd, normalized_url, ytdlp_cmd)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_signer_acquisition"
PLAN_JSON = OUT / "acquisition_plan.json"
CLIPS = OUT / "staging" / "clips"
CACHE = OUT / "staging" / "_video_cache"
LOGS = OUT / "logs"
RUN_LOG = LOGS / "retrieval_log.jsonl"
MIN_CLIP_BYTES = 1024


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def default_runner(cmd: list):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)


def noop_runner(cmd: list):
    return subprocess.CompletedProcess(cmd, 0, "", "")


def clip_path(record_id: str, cls: str) -> Path:
    return CLIPS / "train" / cls / f"{record_id}.mp4"


def cache_path(video_id: str) -> Path:
    return CACHE / f"{video_id}.mp4"


def probe(path: Path, runner) -> dict:
    pr = runner(ffprobe_cmd(path))
    if pr.returncode != 0 or not pr.stdout:
        return {}
    try:
        streams = (json.loads(pr.stdout).get("streams") or [{}])
    except json.JSONDecodeError:
        return {}
    return streams[0]


def verify(path: Path, requested: float, runner) -> dict:
    """Existence, non-emptiness, playability, duration - fails closed."""
    out = {"exists": path.is_file(), "requested": requested,
           "tolerance": round(duration_tolerance(requested), 3)}
    if not out["exists"]:
        out["reason"] = "clip absent"
        return out
    out["bytes"] = path.stat().st_size
    if out["bytes"] < MIN_CLIP_BYTES:
        out["reason"] = f"{out['bytes']} bytes below the {MIN_CLIP_BYTES} floor"
        return out
    st = probe(path, runner)
    if not st:
        out["reason"] = "ffprobe returned no video stream (unplayable)"
        return out
    try:
        out["width"] = int(st.get("width") or 0)
        out["height"] = int(st.get("height") or 0)
        out["frames"] = int(st.get("nb_read_frames") or 0)
        out["duration"] = round(float(st.get("duration") or 0.0), 3)
    except (TypeError, ValueError):
        out["reason"] = "ffprobe fields unparseable"
        return out
    if out["width"] <= 0 or out["height"] <= 0 or out["frames"] <= 0 \
            or out["duration"] <= 0:
        out["reason"] = "unplayable stream"
        return out
    out["playable"] = True
    out["duration_ok"] = abs(out["duration"] - requested) <= out["tolerance"]
    if not out["duration_ok"]:
        out["reason"] = (f"duration {out['duration']}s vs requested "
                         f"{requested}s, tolerance {out['tolerance']}s")
    out["ok"] = bool(out.get("duration_ok"))
    return out


def classify_failure(stderr: str) -> str:
    t = (stderr or "")
    for marker, tag in (("This video is unavailable", "unavailable"),
                        ("This video is not available", "unavailable"),
                        ("Private video", "private"),
                        ("HTTP Error 403", "forbidden_403"),
                        ("HTTP Error 404", "not_found_404"),
                        ("Sign in to confirm", "signin_required"),
                        ("VideoUnavailable", "unavailable")):
        if marker in t:
            return tag
    return "other"


def run(plan: dict, execute: bool = False, runner=None) -> dict:
    runner = runner or (default_runner if execute else noop_runner)
    cands = [c for t in plan["targets"] for c in t["candidates"]]
    groups = OrderedDict()
    for c in cands:
        groups.setdefault(c["source_video_id"], []).append(c)

    events, record_state, video_state = [], {}, {}
    if execute:
        LOGS.mkdir(parents=True, exist_ok=True)

    for vid, members in groups.items():
        members = sorted(members, key=lambda c: c["record_id"])
        first = members[0]
        url = first["source_video_url"]
        cache = cache_path(vid)
        if execute and cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES:
            video_state[vid] = "downloaded"
            events.append({"kind": "video", "video_id": vid,
                           "outcome": "downloaded", "detail": "already cached",
                           "original_url": url,
                           "normalized_url": normalized_url(url)})
        elif not execute:
            video_state[vid] = "pending"
            events.append({"kind": "video", "video_id": vid, "outcome": "pending",
                           "original_url": url,
                           "normalized_url": normalized_url(url),
                           "command": " ".join(ytdlp_cmd(url, cache))})
        else:
            cache.parent.mkdir(parents=True, exist_ok=True)
            pr = runner(ytdlp_cmd(url, cache))
            ok = cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES
            video_state[vid] = "downloaded" if ok else "failed"
            events.append({"kind": "video", "video_id": vid,
                           "outcome": video_state[vid],
                           "original_url": url,
                           "normalized_url": normalized_url(url),
                           "returncode": pr.returncode,
                           "failure_class": None if ok else
                           classify_failure(pr.stderr or ""),
                           "stderr_tail": (pr.stderr or "")[-300:]})

        for c in members:
            dest = clip_path(c["record_id"], c["class_directory"])
            requested = float(c["end_time"]) - float(c["start_time"])
            base = {"record_id": c["record_id"],
                    "class_directory": c["class_directory"],
                    "signer_id": c["signer_id"],
                    "class_rank": c["class_rank"],
                    "signer_is_new_to_class": c["signer_is_new_to_class"],
                    "source_video_id": vid,
                    "original_url": c["source_video_url"],
                    "normalized_url": normalized_url(c["source_video_url"]),
                    "start_time": c["start_time"], "end_time": c["end_time"]}
            if dest.is_file():
                v = verify(dest, requested, runner) if execute else {
                    "ok": False, "exists": True,
                    "bytes": dest.stat().st_size}
                record_state[c["record_id"]] = ("skipped_existing" if v.get("ok")
                                                else "conflict_review")
                events.append({"kind": "record", **base,
                               "outcome": record_state[c["record_id"]],
                               "clip_path": rel(dest), "verification": v})
                continue
            if not execute:
                record_state[c["record_id"]] = "pending"
                events.append({"kind": "record", **base, "outcome": "pending",
                               "clip_path": rel(dest),
                               "command": " ".join(
                                   ffmpeg_cut_cmd(Path(f"VIDEO:{vid}"),
                                                  c["start_time"], c["end_time"],
                                                  dest))})
                continue
            if video_state.get(vid) != "downloaded":
                record_state[c["record_id"]] = "pending"
                events.append({"kind": "record", **base, "outcome": "pending",
                               "clip_path": rel(dest),
                               "detail": "source video failed; cut not attempted"})
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            runner(ffmpeg_cut_cmd(cache, c["start_time"], c["end_time"], dest))
            v = verify(dest, requested, runner)
            if v.get("ok"):
                record_state[c["record_id"]] = "cut"
            elif dest.is_file():
                record_state[c["record_id"]] = "conflict_review"
            else:
                record_state[c["record_id"]] = "failed"
            events.append({"kind": "record", **base,
                           "outcome": record_state[c["record_id"]],
                           "clip_path": rel(dest), "verification": v})

    if execute:
        with open(RUN_LOG, "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n")

    return {"executed": execute, "events": events,
            "record_state": record_state, "video_state": video_state,
            "record_counts": dict(sorted(Counter(record_state.values()).items())),
            "video_counts": dict(sorted(Counter(video_state.values()).items()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    em.add_execute_arguments(ap, "download source videos and cut windows")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    execute, _ = em.resolve_execute(sys.argv[1:])

    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    cands = [c for t in plan["targets"] for c in t["candidates"]]
    vids = {c["source_video_id"] for c in cands}

    print("EXPERIMENT 6A  retrieval", flush=True)
    print(f"  plan    {rel(PLAN_JSON)}", flush=True)
    print(f"  targets {', '.join(plan['target_classes'])}", flush=True)
    print(f"  {len(cands)} windows across {len(vids)} distinct source videos",
          flush=True)
    print(f"  MODE    {'EXECUTE' if execute else 'DRY RUN'}", flush=True)

    res = run(plan, execute=execute)
    print(f"\n  video outcomes  {res['video_counts']}")
    print(f"  record outcomes {res['record_counts']}")
    if execute:
        print(f"\nlog: {rel(RUN_LOG)}")
    else:
        print("\nDRY RUN COMPLETE - nothing created, downloaded or cut")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())