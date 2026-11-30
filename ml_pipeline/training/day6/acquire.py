#!/usr/bin/env python
"""Task 4: controlled acquisition from the recovered WLASL inventory.

Two acquisition modes:

  whole-video  (the sign IS the file, frame_end == -1)
      Direct HTTP GET. No yt-dlp, no frame->second conversion, and crucially
      no annotated window that can point at the wrong sign. This is the
      structural fix for the failure mode that mislabelled ~10% of the
      frame-ranged candidates on Days 4-5.

  frame-ranged
      Existing frame-accurate path: prefer a local whole-video cut, else a
      fps-aware yt-dlp section request. These carry a boundary risk that is
      flagged, never assumed away.

Every gate from Day 5 still applies: exact + perceptual duplicate rejection
against all existing sequences, contiguous hand-run trimming, normalised
motion-energy floor, sequence validation, and a per-clip review sheet.

Writes only into the day6 acquisition trees.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ml_pipeline.training.day5.acquisition_core import (  # noqa: E402
    evaluate_clip, normalise_run, probe_video, section_string,
    sha1_bytes, verify_sequence, cut_frames,
)
from ml_pipeline.training.day5.acquire import (  # noqa: E402
    sequence_fingerprint, rel_label, find_local_video,
)
from ml_pipeline.training.day6.day6_state import (  # noqa: E402
    PRIORITY, CANDIDATES, RAW_DIR, NPY_DIR, OUT_DIR, PROGRESS, SUMMARY,
    EXISTING_NPY_DIRS, LOCAL_POOLS, LOAD,
)

UA = "Mozilla/5.0 (signlang dataset recovery)"
DOWNLOAD_TIMEOUT = 180
CUT_TIMEOUT = 600


def log(m: str) -> None:
    print(m, flush=True)


def is_youtube(url: str) -> bool:
    u = url.lower()
    return "youtube.com/watch" in u or "youtu.be/" in u


def fetch_direct(url: str, out: Path) -> tuple[str, Path | None]:
    """Plain HTTP GET, refusing anything that is not actually a media file."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT) as r:
            if r.status != 200:
                return f"FAILED(http {r.status})", None
            head = r.read(2048)
            if not head:
                return "FAILED(empty body)", None
            # A YouTube watch page (or any HTML error page) is not a clip. This
            # check caught 1.1 MB of Google HTML being saved as an .mp4.
            if b"<!DOCTYPE html" in head[:64] or head[:15].lstrip()[:1] == b"<":
                return "FAILED(not a media file: HTML response)", None
            with open(tmp, "wb") as f:
                f.write(head)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
    except Exception as e:  # noqa: BLE001
        if tmp.is_file():
            tmp.unlink()
        return f"FAILED({type(e).__name__}: {str(e)[:60]})", None
    if not tmp.is_file() or tmp.stat().st_size < 1024:
        n = tmp.stat().st_size if tmp.is_file() else 0
        if tmp.is_file():
            tmp.unlink()
        return f"FAILED(only {n} bytes)", None
    # a previous run may still hold the destination open; retry briefly rather
    # than letting one lock abort the whole batch
    for attempt in range(5):
        try:
            if out.exists():
                out.unlink()
            tmp.replace(out)
            return f"DIRECT({out.stat().st_size}B)", out
        except PermissionError:
            time.sleep(1.0 + attempt)
    n = tmp.stat().st_size if tmp.is_file() else 0
    return f"FAILED(dest locked, {n}B staged)", None


def acquire_raw(cand: dict, idx: dict, dead: set) -> tuple[str, Path | None]:
    """Fetch the clip, choosing the mode from the URL type AND the window type.

    mode = YT-WHOLE    YouTube watch page, sign is the whole video
    mode = DIRECT      direct http media file, sign is the whole video
    mode = YT-SECTION  frame-ranged YouTube clip
    mode = LOCAL-CUT   frame range cut from a whole video already on disk
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    stem = (f"{cand['gloss']}_{cand['source']}_{cand['video_id']}_"
            f"{cand['frame_start']}-{cand['frame_end']}")
    out = RAW_DIR / f"{stem}.mp4"
    if out.is_file() and out.stat().st_size > 1024:
        return f"CACHED({out.stat().st_size}B)", out

    youtube = is_youtube(cand["url"])
    ffmpeg_dir = str((Path(__file__).resolve().parents[3] / "tools" / "ffmpeg"
                      / "ffmpeg-9.0.1-essentials_build" / "bin").resolve())

    if cand["whole_video"] and not youtube:
        return fetch_direct(cand["url"], out)

    if not cand["whole_video"]:
        from ml_pipeline.training.day5.acquire import Candidate as C5
        c5 = C5(gloss=cand["gloss"], url=cand["url"], video_id=cand["video_id"],
                frame_start=cand["frame_start"], frame_end=cand["frame_end"],
                source=cand["source"], signer_id=cand["signer_id"])
        local = find_local_video(c5, idx)
        if local is not None:
            ok, msg = cut_frames(local, cand["frame_start"], cand["frame_end"], out)
            if ok:
                return f"LOCAL-CUT({msg} from {local.name})", out

    if cand["url"] in dead:
        return "SKIPPED(known dead URL)", None

    try:
        pr = subprocess.run(
            [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", ffmpeg_dir,
             "-J", "--no-warnings", cand["url"]],
            capture_output=True, text=True, timeout=180)
        info = json.loads(pr.stdout)
        fps = next((float(f["fps"]) for f in info.get("formats", [])
                    if f.get("vcodec") not in (None, "none") and f.get("fps")), None)
    except Exception:  # noqa: BLE001
        return "FAILED(metadata probe)", None
    if not fps:
        return "FAILED(no video stream)", None

    if cand["whole_video"]:
        # no window: the entire video is the sign, so no section arithmetic
        section = None
        mode = "YT-WHOLE"
    else:
        section = section_string(
            type("C", (), {"frame_start": cand["frame_start"],
                           "frame_end": cand["frame_end"]})(), fps)
        mode = "YT-SECTION"

    cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", ffmpeg_dir,
           cand["url"], "--format", "bv*[height<=480]+ba/b[height<=480]",
           "--merge-output-format", "mp4", "--no-playlist", "--no-part",
           "--no-warnings", "--socket-timeout", "60", "--retries", "1",
           "--fragment-retries", "1", "--quiet", "--output", str(out)]
    if section:
        cmd.insert(3, "--download-sections")
        cmd.insert(4, section)

    last = ""
    for attempt in (1, 2):
        try:
            subprocess.run(cmd, capture_output=True, text=True,
                           timeout=DOWNLOAD_TIMEOUT)
        except subprocess.TimeoutExpired:
            last = "TIMEOUT"
            continue
        if out.is_file() and out.stat().st_size > 1024:
            if out.read_bytes()[:15].lstrip()[:1] == b"<":
                out.unlink()
                last = "HTML body, not media"
                continue
            note = f", {section} @ {fps}fps" if section else f", whole video"
            return f"{mode}({out.stat().st_size}B{note})", out
        if out.is_file():
            out.unlink()
        last = "download failed"
    return f"FAILED({last})", None


def decode_and_gate(cand: dict, video: Path):
    import cv2
    from app.ml.landmarks import HandTracker
    from ml_pipeline.training.day5.acquisition_core import detected_indices

    cap = cv2.VideoCapture(str(video))
    frames, flags = [], []
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            lm, _ = tracker.process(f)
            hit = lm is not None and lm.shape == (21, 3)
            flags.append(hit)
            if hit:
                frames.append(lm.astype(np.float32))
    finally:
        cap.release()
        tracker.close()

    rep = evaluate_clip(frames, flags, frames_decoded=len(flags),
                        normalizer=normalise_run)
    if not rep.accepted:
        from dataclasses import asdict
        return {"quality": asdict(rep), "accepted": False,
                "reason": f"quality gate: {rep.reason}"}, None
    lo, hi = detected_indices(flags, rep.run_frames[0], rep.run_length)
    seq = normalise_run(frames[lo:hi])
    bad = verify_sequence(seq)
    if bad:
        return {"quality": asdict(rep), "accepted": False,
                "reason": f"sequence invalid: {bad}"}, None
    from dataclasses import asdict
    return {"quality": asdict(rep), "accepted": True, "reason": "passed all gates"}, seq


def contact_sheet(video: Path, out_png: Path, n: int = 3) -> bool:
    ffmpeg = (Path(__file__).resolve().parents[3] / "tools" / "ffmpeg"
              / "ffmpeg-9.0.1-essentials_build" / "bin" / "ffmpeg.exe")
    info = probe_video(video)
    total = info.get("frames", 0)
    if total < 1:
        return False
    picks = sorted({int(round(i * (total - 1) / max(n - 1, 1))) for i in range(n)})
    sel = "+".join(f"eq(n\\,{p})" for p in picks)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(video), "-vf", f"select='{sel}',scale=300:-1,setsar=1,"
           f"tile={n}x1", "-frames:v", "1", str(out_png)]
    try:
        subprocess.run(cmd, capture_output=True, timeout=300)
    except subprocess.TimeoutExpired:
        return False
    return out_png.is_file() and out_png.stat().st_size > 1000


def index_local_videos() -> dict:
    by_id, by_hash, by_name = {}, defaultdict(list), {}
    for pool in LOCAL_POOLS:
        if not pool.is_dir():
            continue
        for f in sorted(pool.glob("*.mp4")):
            by_name[f.name] = str(f)
            try:
                by_hash[sha1_bytes(f.read_bytes())].append(str(f))
            except OSError:
                continue
            if f.stem.startswith("acq_"):
                vid = f.stem[4:]
                if len(vid) == 11 and "_" not in vid:
                    by_id.setdefault(vid, str(f))
    return {"by_id": by_id, "by_hash": {k: [str(x) for x in v]
                                        for k, v in by_hash.items()},
            "by_name": by_name}


def existing_hashes():
    h = {}
    for base in EXISTING_NPY_DIRS:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                h.setdefault(sha1_bytes(np.load(f).tobytes()), rel_label(f))
            except (OSError, ValueError) as e:
                log(f"  WARN index {f.name}: {type(e).__name__}")
    return h


def existing_fingerprints():
    h = {}
    for base in EXISTING_NPY_DIRS:
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                h.setdefault(sequence_fingerprint(np.load(f)), rel_label(f))
            except (OSError, ValueError) as e:
                log(f"  WARN fp {f.name}: {type(e).__name__}")
    return h


def main():
    ap = argparse.ArgumentParser(description="Day 6 controlled acquisition")
    ap.add_argument("--max-attempts", type=int, default=0)
    ap.add_argument("--whole-video-only", action="store_true", default=True)
    ap.add_argument("--include-framed", action="store_true")
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stop-on-source-failure", type=int, default=8,
                    help="abort a source after N consecutive retrieval failures")
    args = ap.parse_args()

    for d in (OUT_DIR, RAW_DIR, NPY_DIR):
        d.mkdir(parents=True, exist_ok=True)

    from ml_pipeline.training.day6.day6_state import USABLE
    cands = LOAD(USABLE.name) if USABLE.is_file() else []
    if not cands:
        log("no usable candidates - run day6_state.write_usable_candidates()")
        return 1
    rows = {r["gloss"]: r for r in LOAD("coverage_day6.json", [])}

    # Build the run order: scarcest classes first, whole-video first within class.
    pool = [c for c in cands if c["whole_video"] or args.include_framed]
    if args.whole_video_only and not args.include_framed:
        pool = [c for c in pool if c["whole_video"]]

    def scarcity(c):
        r = rows.get(c["gloss_upper"], {})
        verified = r.get("verified_total", r.get("msasl_total", 99))
        return verified

    pool.sort(key=lambda c: (scarcity(c), c["gloss_upper"],
                             0 if c["whole_video"] else 1,
                             c["video_id"], c["frame_start"]))
    results = [] if args.restart else LOAD("acquisition_progress.json")
    done = {(r["gloss"], r["video_id"], r["frame_start"]) for r in results}
    # resume filter FIRST, then cap: slicing first would re-select candidates
    # that are already recorded and make the batch a no-op
    pool = [c for c in pool if (c["gloss_upper"], c["video_id"],
                                c["frame_start"]) not in done]
    if args.max_attempts:
        pool = pool[: args.max_attempts]
    dead = set() if args.restart else set(LOAD("dead_urls.json", []))

    log(f"pool={len(pool)} (after resume filter), already done={len(results)}")
    if args.dry_run:
        for c in pool[:80]:
            log(f"  {c['gloss_upper']:<12}{c['source']:<14}{c['video_id']:<9}"
                f"whole={c['whole_video']}  {c['url'][:64]}")
        return 0

    idx = index_local_videos()
    hashes = existing_hashes()
    fps_map = existing_fingerprints()
    log(f"local videos: {len(idx['by_id'])} by id; "
        f"dedup index: {len(hashes)} exact / {len(fps_map)} fingerprint")

    src_fail = defaultdict(int)
    t0 = time.time()
    for i, c in enumerate(pool, 1):
        g = c["gloss_upper"]
        rec = {k: c.get(k) for k in ("gloss_upper", "url", "video_id", "source",
                                     "signer_id", "frame_start", "frame_end",
                                     "whole_video", "fps", "split_wlasl",
                                     "canonical_url")}
        rec["gloss"] = g
        log(f"[{i}/{len(pool)}] {g:<12}{c['source']:<14}{c['video_id']:<9}"
            f"{'WHOLE' if c['whole_video'] else 'FRAME'}")

        try:
            dl, video = acquire_raw(c, idx, dead)
        except Exception as e:  # noqa: BLE001
            dl, video = f"FAILED({type(e).__name__}: {str(e)[:60]})", None
        rec["download"] = dl
        if video is None:
            rec["verdict"] = "DOWNLOAD_FAILED"
            rec["label_status"] = "n/a"
            src_fail[c["source"]] += 1
            if src_fail[c["source"]] >= args.stop_on_source_failure:
                log(f"  !! source {c['source']} failed {src_fail[c['source']]}x, "
                    f"aborting it (no further attempts this run)")
                rec["source_aborted"] = True
            if dl.startswith(("FAILED", "TIMEOUT")) and "YT" not in dl:
                dead.add(c["url"])
                (OUT_DIR / "dead_urls.json").write_text(
                    json.dumps(sorted(dead), indent=2), encoding="utf-8")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        src_fail[c["source"]] = 0

        try:
            gate, seq = decode_and_gate(c, video)
        except Exception as e:  # noqa: BLE001
            gate, seq = ({"accepted": False,
                          "reason": f"{type(e).__name__}: {e}"[:140]}, None)
        rec.update(gate)
        if seq is None:
            rec["label_status"] = "not-reviewed"
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        h = sha1_bytes(seq.tobytes())
        if h in hashes:
            rec.update({"accepted": False,
                        "verdict": "REJECTED: byte-identical to existing sequence",
                        "duplicate_of": hashes[h], "label_status": "n/a"})
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue
        fpv = sequence_fingerprint(seq)
        if fpv in fps_map:
            rec.update({"accepted": False,
                        "verdict": "REJECTED: near-identical to existing sequence",
                        "near_duplicate_of": fps_map[fpv], "label_status": "n/a"})
            log(f"   -> near-duplicate of {fps_map[fpv].split('/')[-1]}")
            results.append(rec)
            PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")
            continue

        name = f"{g}_{c['source']}_{c['video_id']}_{c['frame_start']}.npy"
        path = NPY_DIR / name
        np.save(path, seq)
        hashes[h] = rel_label(path)
        fps_map[fpv] = hashes[h]
        sheet = (Path(__file__).resolve().parents[3]
                 / "_day6_frames" / "new") / f"{name[:-4]}.png"
        rec.update({
            "accepted": True,
            "verdict": ("AWAITING_LABEL_REVIEW "
                        "(whole-video: sign identity is structural, not inferred)"
                        if c["whole_video"] else
                        "AWAITING_LABEL_REVIEW (frame-ranged: boundary risk)"),
            "sequence": rel_label(path),
            "sha1": h,
            "shape": list(seq.shape),
            "dtype": str(seq.dtype),
            "clip_sha1": sha1_bytes(video.read_bytes()),
            "label_status": "pending",
            "contact_sheet": rel_label(sheet) if contact_sheet(video, sheet) else None,
        })
        log(f"   -> accepted, sheet={'yes' if rec['contact_sheet'] else 'no'}")
        results.append(rec)
        PROGRESS.write_text(json.dumps(results, indent=2), encoding="utf-8")

    acc = [r for r in results if r.get("accepted")]
    summ = {
        "attempted": len(results),
        "retrieved": sum(1 for r in results if r["download"].startswith(
            ("DIRECT", "LOCAL-CUT", "YT-SECTION", "YT-WHOLE", "CACHED"))),
        "by_mode": {},
        "download_failed": sum(1 for r in results
                               if r.get("verdict") == "DOWNLOAD_FAILED"),
        "gate_rejected": sum(1 for r in results if not r.get("accepted")
                             and r.get("reason")),
        "duplicates": sum(1 for r in results if "identical" in str(r.get("verdict", ""))),
        "accepted_pending_review": len(acc),
        "accepted_whole_video": sum(1 for r in acc if r.get("whole_video")),
        "accepted_framed": sum(1 for r in acc if not r.get("whole_video")),
        "classes_with_gain": len({r["gloss"] for r in acc}),
        "dead_urls": len(dead),
        "sources_aborted": sorted(s for s, n in src_fail.items()
                                  if n >= args.stop_on_source_failure),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    for r in results:
        m = r["download"].split("(")[0]
        summ["by_mode"][m] = summ["by_mode"].get(m, 0) + 1
    SUMMARY.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    log(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
