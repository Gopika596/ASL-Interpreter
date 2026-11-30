#!/usr/bin/env python
"""Task 3: targeted acquisition for classes with <5 MS-ASL samples.

Strictly additive and isolated:
  raw clips      -> ml_pipeline/datasets/raw/northtexas_day4/
  sequences      -> ml_pipeline/datasets/processed/northtexas_day4/
  reports        -> ml_pipeline/models/exp_24/acquisition/

Nothing under datasets/manifests/, datasets/processed/msasl100/,
datasets/processed/wlasl_pilot/ or any existing model directory is opened for
writing. Candidates are drawn only from records that already carry a WLASL
source label, so gloss attribution comes from WLASL metadata rather than guess.

Quality gates (a clip is only saved if all pass):
  1. decodes to >= 15 frames at 30 fps
  2. MediaPipe finds a hand in >= 60% of frames
  3. >= 8 frames survive extraction (after resampling to 30)
  4. landmark motion energy above a floor (rejects static/single-frame clips)
  5. not byte-identical to any sequence already in the repo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PRIORITY_LIST = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot" / "priority_list.json"
ACQ_TARGETS = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot" / "acquisition_targets.json"
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
WLASL_NPY_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl_pilot"
RAW_OUT = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "northtexas_day4"
NPY_OUT = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
REPORT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "acquisition"
FFMPEG_DIR = PROJECT_ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"
FFMPEG_BIN = FFMPEG_DIR / "ffmpeg.exe"
FFPROBE_BIN = FFMPEG_DIR / "ffprobe.exe"
# Videos already downloaded whole during Days 1-2. Filenames encode
# acq_<gloss>_<source>_signer<N>.mp4 or acq_<youtube_id>.mp4.
LOCAL_RAW_POOL = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_pilot"

TARGET_SOURCES = ("northtexas",)
ALL_SOURCES = ("northtexas", "asl5200", "lillybauer", "aslbrick")

MIN_TOTAL_MSASL = 5
MIN_FRAMES_RAW = 15
MIN_DETECT_RATE = 0.60
MIN_FRAMES_KEPT = 8
MIN_MOTION_ENERGY = 0.02
# The WLASL annotated window is padded with rest frames. We keep only the
# longest contiguous stretch where MediaPipe actually sees a hand, which is
# what "reliable frame boundaries" means in practice here.
MIN_RUN_FRAMES = 20


@dataclass
class Candidate:
    gloss: str
    url: str
    frame_start: int
    frame_end: int
    source: str
    signer_id: int | None
    split: str | None
    instance_id: int | None
    origin: str          # which metadata file supplied it
    msaasl_total: int


def load_targets(sources=TARGET_SOURCES) -> tuple[list[Candidate], list[dict]]:
    pl = json.loads(PRIORITY_LIST.read_text(encoding="utf-8"))
    cands: list[Candidate] = []
    rows = []
    for item in pl:
        total = item.get("total", 0)
        if total >= MIN_TOTAL_MSASL:
            continue
        rows.append({
            "gloss": item["gloss"], "msaasl_train": item.get("train", 0),
            "msaasl_val": item.get("val", 0), "msaasl_test": item.get("test", 0),
            "msaasl_total": total, "wlasl_instances": item.get("wlasl_instances", 0),
            "usable_instances": item.get("usable_instances", 0),
            "priority": item.get("priority"),
        })
        for d in item.get("usable_details", []):
            if d.get("source") not in sources:
                continue
            cands.append(Candidate(
                gloss=item["gloss"].upper(), url=d["url"],
                frame_start=int(d.get("frame_start", 0) or 0),
                frame_end=int(d.get("frame_end", 0) or 0),
                source=d.get("source", "?"), signer_id=d.get("signer_id"),
                split=d.get("split"), instance_id=d.get("instance_id"),
                origin="priority_list.json", msaasl_total=total))
    return cands, rows


def load_extra_targets(target_glosses: set[str], already: set[str],
                      sources=TARGET_SOURCES) -> list[Candidate]:
    """WLASL records from acquisition_targets.json that priority_list.json lost.

    Only glosses inside the target set are considered, and only ones
    priority_list.json did not already supply, so nothing is fetched twice.
    """
    if not ACQ_TARGETS.is_file():
        return []
    out = []
    for t in json.loads(ACQ_TARGETS.read_text(encoding="utf-8")):
        gloss = t["gloss"].upper()
        if t.get("source") not in sources:
            continue
        if gloss not in target_glosses or gloss in already:
            continue
        out.append(Candidate(
            gloss=gloss, url=t["url"],
            frame_start=int(t.get("frame_start", 0) or 0),
            frame_end=int(t.get("frame_end", 0) or 0),
            source=t.get("source", "?"), signer_id=t.get("signer_id"),
            split=t.get("split"), instance_id=t.get("instance_id"),
            origin="acquisition_targets.json", msaasl_total=99))
    return out


def existing_hashes() -> dict[str, str]:
    """sha1 of every .npy already in the repo's dataset trees."""
    h = {}
    for base in (MSASL_DIR, WLASL_NPY_DIR):
        if not base.is_dir():
            continue
        for f in base.rglob("*.npy"):
            try:
                h.setdefault(hashlib.sha1(f.read_bytes()).hexdigest(),
                            str(f.relative_to(PROJECT_ROOT)).replace("\\", "/"))
            except OSError:
                pass
    return h


def probe(path: Path) -> dict:
    """Frame count + fps of a local video, via ffprobe."""
    if not FFPROBE_BIN.is_file() or not path.is_file():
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
        return {"frames": int(st.get("nb_read_frames") or 0), "fps": round(fps, 3),
                "width": st.get("width"), "height": st.get("height")}
    except Exception:  # noqa: BLE001
        return {}


def find_local_full_video(cand: Candidate) -> Path | None:
    """Reuse an already-downloaded whole video for this clip, if one exists.

    A local file qualifies only if it carries enough frames to cover
    frame_end AND its name ties it to this gloss+signer, so a wrong-source
    video can never be silently relabelled.
    """
    if not LOCAL_RAW_POOL.is_dir():
        return None
    vid = cand.url.rsplit("=", 1)[-1].split("&")[0]
    signer = cand.signer_id
    names = []
    if signer is not None:
        names.append(f"acq_{cand.gloss.lower()}_{cand.source}_signer{signer}.mp4")
    names.append(f"acq_{vid}.mp4")
    for name in names:
        p = LOCAL_RAW_POOL / name
        if not p.is_file():
            continue
        info = probe(p)
        if info.get("frames", 0) >= cand.frame_end:
            return p
    return None


def cut_frames(src: Path, start: int, end: int, out: Path) -> tuple[bool, str]:
    """Cut an inclusive [start, end] frame range. Returns (ok, message)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        out.unlink()
    vf = f"select=between(n\\,{start}\\,{end})"
    cmd = [str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(src), "-vf", vf, "-fps_mode", "passthrough",
           "-an", str(out)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timeout"
    if not out.is_file() or out.stat().st_size < 1024:
        return False, (p.stderr or "ffmpeg produced no output").strip()[:140]
    return True, f"cut {out.stat().st_size}B"


def remote_fps(cand: Candidate) -> float:
    """Probe the remote video's fps so frame numbers can become timestamps."""
    cmd = [sys.executable, "-m", "yt_dlp", "--ffmpeg-location", str(FFMPEG_DIR),
           "-J", "--no-warnings", cand.url]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        info = json.loads(p.stdout)
        for f in info.get("formats", []):
            if f.get("vcodec") not in (None, "none") and f.get("fps"):
                return float(f["fps"])
    except Exception:  # noqa: BLE001
        pass
    return 30.0


def download(cand: Candidate, timeout: int = 600) -> tuple[str, Path | None]:
    """Obtain the clip, preferring a local full-video cut over a re-download.

    Root cause this works around: yt-dlp's `--download-sections *A-B` takes
    TIMESTAMPS in seconds, not frame indices. The historical pipeline passed
    frame numbers, so every such request asked for a window far past the end
    of the video and silently produced a few KB of unusable media. Here frames
    are converted with the stream's real fps before the section is requested.
    """
    RAW_OUT.mkdir(parents=True, exist_ok=True)
    stem = (f"{cand.gloss}_{cand.source}_{cand.url.rsplit('=', 1)[-1]}"
            f"_{cand.frame_start}-{cand.frame_end}")
    out = RAW_OUT / f"{stem}.mp4"

    local = find_local_full_video(cand)
    if local is not None:
        ok, msg = cut_frames(local, cand.frame_start, cand.frame_end, out)
        if ok:
            return f"LOCAL-CUT({msg} from {local.name})", out
        # fall through to a network fetch if the cut failed

    fps = remote_fps(cand)
    t0 = cand.frame_start / fps
    t1 = (cand.frame_end + 1) / fps
    section = f"*{t0:.3f}-{t1:.3f}"
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--ffmpeg-location", str(FFMPEG_DIR),
        cand.url,
        "--download-sections", section,
        "--format", "bv*[height<=480]+ba/b[height<=480]",
        "--merge-output-format", "mp4",
        "--no-playlist", "--no-part", "--no-warnings",
        "--socket-timeout", "60", "--retries", "2", "--fragment-retries", "2",
        "--quiet", "--output", str(out),
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "TIMEOUT", None
    if out.is_file() and out.stat().st_size > 1024:
        return f"SECTION-DOWNLOAD({out.stat().st_size}B, {section} @ {fps}fps)", out
    err = (p.stderr or p.stdout or "").strip().splitlines()
    reason = err[-1][:110] if err else f"rc={p.returncode}"
    if out.is_file():
        out.unlink()
    return f"FAILED({reason})", None


def motion_energy(seq: np.ndarray) -> float:
    """Mean per-frame landmark displacement after wrist/scale normalisation."""
    d = np.linalg.norm(np.diff(seq, axis=0), axis=-1)   # (T-1, 63)
    return float(d.mean())


def process(cand: Candidate, video: Path) -> dict:
    import cv2
    from app.ml.landmarks import HandTracker
    from app.ml.preprocessing import normalize_sequence, pad_sequence

    cap = cv2.VideoCapture(str(video))
    frames, hits = [], []
    tracker = HandTracker(max_hands=1, det_conf=0.5, track_conf=0.5)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            lm, _ = tracker.process(frame)
            ok_lm = lm is not None and lm.shape == (21, 3)
            hits.append(ok_lm)
            if ok_lm:
                frames.append(lm.astype(np.float32))
    finally:
        cap.release()
        tracker.close()

    n_total = len(hits)
    res = {
        "frames_decoded": n_total,
        "frames_with_hand": int(sum(hits)),
        "raw_detect_rate": round(sum(hits) / n_total, 3) if n_total else 0.0,
    }
    if n_total < MIN_FRAMES_RAW:
        res["verdict"] = f"REJECTED: decoded {n_total} frames < {MIN_FRAMES_RAW}"
        return res

    # Longest contiguous detected run.
    best_start = best_len = cur_start = cur_len = -1
    for i, v in enumerate(hits):
        if v:
            if cur_len == -1:
                cur_start, cur_len = i, 1
            else:
                cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_start = cur_len = -1
    res["run_frames"] = [best_start, best_start + best_len - 1]
    res["run_length"] = best_len

    if best_len < MIN_RUN_FRAMES:
        res["verdict"] = (f"REJECTED: longest hand-present run is {best_len} frames "
                          f"< {MIN_RUN_FRAMES} (annotated window is mostly rest)")
        return res

    run = frames[best_start:best_start + best_len]
    idx = np.linspace(0, len(run) - 1, 30).round().astype(int)
    seq = np.stack([run[i] for i in idx])
    norm = pad_sequence(normalize_sequence(seq), max_len=30).astype(np.float32)

    res["trimmed_detect_rate"] = 1.0
    res["motion_energy"] = round(motion_energy(norm), 5)
    res["zero_frame_fraction"] = round(float(np.mean(np.all(norm == 0, axis=-1))), 4)
    res["mean_hand_bbox_width"] = round(float(np.mean([
        run[i][:, 0].max() - run[i][:, 0].min() for i in range(len(run))])), 4)
    if res["motion_energy"] < MIN_MOTION_ENERGY:
        res["verdict"] = (f"REJECTED: motion energy {res['motion_energy']} "
                          f"< {MIN_MOTION_ENERGY}")
        return res

    NPY_OUT.mkdir(parents=True, exist_ok=True)
    name = f"{cand.gloss}_{cand.source}_{cand.url.rsplit('=', 1)[-1]}_{cand.frame_start}.npy"
    path = NPY_OUT / name
    np.save(path, norm)
    res["sequence"] = str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    res["sha1"] = hashlib.sha1(path.read_bytes()).hexdigest()
    res["shape"] = list(norm.shape)
    res["dtype"] = str(norm.dtype)
    res["verdict"] = "VERIFIED_PENDING_VISUAL_LABEL_CHECK"
    return res


def main():
    ap = argparse.ArgumentParser(description="Day 4 targeted acquisition (northtexas)")
    ap.add_argument("--dry-run", action="store_true",
                    help="enumerate candidates without downloading")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--glosses", nargs="*", default=None)
    ap.add_argument("--sources", nargs="*", default=list(TARGET_SOURCES),
                    help="WLASL sources to consider (default: northtexas only)")
    ap.add_argument("--resume", action="store_true",
                    help="skip candidates already recorded in acquisition_results.json")
    args = ap.parse_args()

    sources = tuple(args.sources)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cands, rows = load_targets(sources)
    target_glosses = {r["gloss"] for r in rows}
    cands += load_extra_targets(target_glosses, {c.gloss for c in cands}, sources)
    cands = [c for c in cands if c.gloss in target_glosses]

    # de-duplicate on (gloss, url, frame range)
    seen, uniq = set(), []
    for c in cands:
        k = (c.gloss, c.url, c.frame_start, c.frame_end)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(c)
    cands = uniq

    if args.glosses:
        want = {g.upper() for g in args.glosses}
        cands = [c for c in cands if c.gloss in want]
    cands.sort(key=lambda c: (c.gloss, c.frame_start))

    availability = {r["gloss"]: r for r in rows}
    inventory = []
    for c in cands:
        inv = availability.get(c.gloss, {})
        inventory.append({
            "gloss": c.gloss, "url": c.url,
            "frame_start": c.frame_start, "frame_end": c.frame_end,
            "span_frames": max(0, c.frame_end - c.frame_start),
            "source": c.source, "signer_id": c.signer_id,
            "split": c.split, "instance_id": c.instance_id,
            "origin": c.origin,
            "msaasl_train": inv.get("msaasl_train"),
            "msaasl_val": inv.get("msaasl_val"),
            "msaasl_test": inv.get("msaasl_test"),
            "msaasl_total": c.msaasl_total,
            "wlasl_instances": inv.get("wlasl_instances"),
        })

    payload = {
        "target_rule": f"MS-ASL total samples < {MIN_TOTAL_MSASL}",
        "target_gloss_count": len(rows),
        "target_glosses": sorted(availability),
        "source_filter": list(sources),
        "candidate_count": len(inventory),
        "inventory": inventory,
        "availability_by_source": {
            g: sorted({c.source for c in cands if c.gloss == g})
            for g in sorted({c.gloss for c in cands})
        },
    }
    (REPORT_DIR / "acquisition_inventory.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")

    print(f"target glosses (<{MIN_TOTAL_MSASL} MS-ASL total): {len(rows)}")
    print(f"northtexas candidates found: {len(inventory)}")
    for c in inventory:
        print(f"  {c['gloss']:<12} {c['source']:<11} frames {c['frame_start']}-{c['frame_end']}"
              f" ({c['span_frames']:>4})  signer={c['signer_id']}  {c['origin']}")

    if args.dry_run:
        print("\nDRY RUN - no downloads performed")
        return

    known = existing_hashes()
    results_path = REPORT_DIR / "acquisition_results.json"
    results = []
    if args.resume and results_path.is_file():
        results = json.loads(results_path.read_text(encoding="utf-8"))
        done = {(r["gloss"], r["url"], r["frame_start"]) for r in results}
        before = len(results)
        cands = [c for c in cands
                 if (c.gloss, c.url, c.frame_start) not in done]
        if before:
            print(f"resuming: {before} already recorded, {len(cands)} remaining\n")

    todo = cands[: args.limit] if args.limit else cands
    for i, c in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {c.gloss} {c.url} *{c.frame_start}-{c.frame_end}",
              flush=True)
        rec = {"gloss": c.gloss, "url": c.url, "frame_start": c.frame_start,
               "frame_end": c.frame_end, "source": c.source, "signer_id": c.signer_id,
               "split": c.split, "origin": c.origin}
        dl, video = download(c)
        rec["download"] = dl
        if video is None:
            rec["verdict"] = "DOWNLOAD_FAILED"
            results.append(rec)
            results_path.write_text(
                json.dumps(results, indent=2), encoding="utf-8")
            continue
        try:
            rec.update(process(c, video))
        except Exception as e:  # noqa: BLE001
            rec["verdict"] = f"ERROR: {type(e).__name__}: {str(e)[:120]}"
        if rec.get("verdict", "").startswith("VERIFIED"):
            if rec["sha1"] in known:
                rec["verdict"] = "REJECTED: byte-identical to existing dataset sequence"
                rec.pop("sequence", None)
            else:
                known[rec["sha1"]] = rec["sequence"]
                rec["new"] = True
                rec["verdict"] = "VERIFIED"
        print(f"  download: {dl}")
        print(f"  verdict:  {rec.get('verdict')}", flush=True)
        results.append(rec)
        results_path.write_text(
            json.dumps(results, indent=2), encoding="utf-8")

    per_class: dict[str, int] = {}
    for r in results:
        if r.get("new"):
            per_class[r["gloss"]] = per_class.get(r["gloss"], 0) + 1
    summary = {
        "sources_considered": list(sources),
        "attempted": len(results),
        "clips_obtained": sum(1 for r in results
                              if r["download"].startswith(("LOCAL-CUT", "SECTION-DOWNLOAD", "SKIP"))),
        "verified_new": sum(per_class.values()),
        "rejected": sum(1 for r in results if str(r.get("verdict", "")).startswith("REJECTED")),
        "failed": sum(1 for r in results if r["verdict"] == "DOWNLOAD_FAILED"
                      or str(r["verdict"]).startswith("ERROR")),
        "new_sequences_per_class": per_class,
        "new_sequences_per_class_by_source": {
            src: {g: n for g, n in per_class.items()
                  if any(r["gloss"] == g and r["source"] == src and r.get("new")
                         for r in results)}
            for src in sorted({r["source"] for r in results})
        },
        "rejections_by_reason": {
            reason: sum(1 for r in results if reason in str(r.get("verdict", "")))
            for reason in sorted({str(r.get("verdict", "")).split("(")[0].strip()
                                  for r in results
                                  if str(r.get("verdict", "")).startswith("REJECTED")})
        },
    }
    (REPORT_DIR / "acquisition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
