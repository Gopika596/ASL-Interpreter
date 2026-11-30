#!/usr/bin/env python
"""Day 1 Step 1: retrieve and cut the prioritised official MS-ASL batch.

One download per distinct source video, then one re-encoded cut per annotated
window using the approved metadata timestamps. Re-encode, never stream-copy:
``-c copy`` snaps to the nearest keyframe and would silently shift the window.

Retrieval primitives are **imported** from ``experiment6.acquire_batch`` - the
command builders, the clip verifier and the failure classifier, all validated in
Experiment 6A. Only the output roots differ, and every output stays under
``ml_pipeline/models/exp_100_recovery_batch1/``. Nothing in Experiment 6 or any
earlier experiment is modified, so those experiments' artifacts stay valid.

Per-record terminal states: ``cut``, ``skipped_existing``, ``conflict_review``,
``failed``, ``pending``. Every candidate reaches exactly one and none is
silently dropped. Dry run is the default and is inert.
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
from ml_pipeline.training.experiment6.acquire_batch import (  # noqa: E402
    MIN_CLIP_BYTES, classify_failure, ffmpeg_cut_cmd, ffprobe_cmd,
    normalized_url, verify, ytdlp_cmd)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_batch1"
PLAN_JSON = OUT / "recovery_batch_plan.json"
CLIPS = OUT / "staging" / "clips"
CACHE = OUT / "staging" / "_video_cache"
LOGS = OUT / "logs"
RUN_LOG = LOGS / "retrieval_log.jsonl"
DOWNLOAD_TIMEOUT = 900


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def default_runner(cmd: list):
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=DOWNLOAD_TIMEOUT)


def noop_runner(cmd: list):
    return subprocess.CompletedProcess(cmd, 0, "", "")


def clip_path(record_id: str, cls: str) -> Path:
    return CLIPS / "train" / cls / f"{record_id}.mp4"


def cache_path(video_id: str) -> Path:
    return CACHE / f"{video_id}.mp4"


def run(plan: dict, execute: bool = False, runner=None,
        progress_every: int = 10) -> dict:
    runner = runner or (default_runner if execute else noop_runner)
    cands = sorted(plan["candidates"], key=lambda c: c["batch_rank"])
    groups = OrderedDict()
    for c in cands:
        groups.setdefault(c["source_video_id"], []).append(c)

    events, record_state, video_state = [], {}, {}
    t0 = time.time()
    if execute:
        LOGS.mkdir(parents=True, exist_ok=True)
        CACHE.mkdir(parents=True, exist_ok=True)

    for n, (vid, members) in enumerate(groups.items(), 1):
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
            events.append({"kind": "video", "video_id": vid,
                           "outcome": "pending", "original_url": url,
                           "normalized_url": normalized_url(url),
                           "command": " ".join(ytdlp_cmd(url, cache))})
        else:
            pr = runner(ytdlp_cmd(url, cache))
            ok = cache.is_file() and cache.stat().st_size >= MIN_CLIP_BYTES
            video_state[vid] = "downloaded" if ok else "failed"
            events.append({"kind": "video", "video_id": vid,
                           "outcome": video_state[vid], "original_url": url,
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
                    "batch_rank": c["batch_rank"],
                    "phase": c.get("phase"),
                    "signer_is_new_to_class": c.get("signer_is_new_to_class"),
                    "source_video_id": vid,
                    "original_url": c["source_video_url"],
                    "normalized_url": normalized_url(c["source_video_url"]),
                    "start_time": c["start_time"], "end_time": c["end_time"],
                    "gloss": c.get("gloss")}
            if dest.is_file():
                v = (verify(dest, requested, runner) if execute
                     else {"ok": False, "exists": True,
                           "bytes": dest.stat().st_size})
                record_state[c["record_id"]] = ("skipped_existing"
                                                if v.get("ok")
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
                                                  c["start_time"],
                                                  c["end_time"], dest))})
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

        if execute and n % progress_every == 0:
            print(f"    {n}/{len(groups)} videos | clips "
                  f"{sum(1 for v in record_state.values() if v == 'cut')} | "
                  f"{time.time() - t0:.0f}s", flush=True)

    if execute:
        with open(RUN_LOG, "a", encoding="utf-8") as f:
            for e in events:
                f.write(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n")

    return {"executed": execute, "events": events,
            "record_state": record_state, "video_state": video_state,
            "seconds": round(time.time() - t0, 1),
            "record_counts": dict(sorted(Counter(record_state.values()).items())),
            "video_counts": dict(sorted(Counter(video_state.values()).items()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    em.add_execute_arguments(ap, "download source videos and cut windows")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    execute, _ = em.resolve_execute(sys.argv[1:])

    plan = json.loads(PLAN_JSON.read_text(encoding="utf-8"))
    print("DAY 1 STEP 1  retrieval", flush=True)
    print(f"  plan   {rel(PLAN_JSON)}", flush=True)
    print(f"  {plan['records_selected']} records / "
          f"{plan['distinct_source_videos']} videos / "
          f"{plan['classes_selected']} classes", flush=True)
    print(f"  clips  {CLIPS}", flush=True)
    print(f"  MODE   {'EXECUTE' if execute else 'DRY RUN'}", flush=True)
    if execute:
        print("  retrieving (this takes a while; dead links time out)", flush=True)
    res = run(plan, execute=execute)
    print(f"\n  video outcomes  {res['video_counts']}")
    print(f"  record outcomes {res['record_counts']}")
    print(f"  elapsed {res['seconds']}s")
    if execute:
        print(f"\nlog: {rel(RUN_LOG)}")
    else:
        print("\nDRY RUN COMPLETE - nothing created, downloaded or cut")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())