"""MS-ASL dataset preparation pipeline.

Connects the Microsoft MS-ASL annotations (data/raw/MS-ASL/...json) to this
project's dynamic-word trainer in three stages:

  1) plan   : pick word classes and build a download manifest
  2) fetch  : (optional) download clips with yt-dlp if not already local
  3) extract: run MediaPipe on every clip -> landmark sequences saved to
              data/raw_seq/<WORD>.npy in exactly the format train.py expects

Usage:
    .venv\\Scripts\\python.exe scripts\\msasl_prepare.py plan --words 50
    .venv\\Scripts\\python.exe scripts\\msasl_prepare.py fetch
    .venv\\Scripts\\python.exe scripts\\msasl_prepare.py extract --max-per-word 12
    .venv\\Scripts\\python.exe main.py train        # trains letter + word models

Notes
-----
* MS-ASL ships annotations only; clips live on YouTube and some links die
  over time. `fetch` skips dead ones; `extract` uses whatever succeeded.
* Landmark-sequence training is far lighter than video CNNs: it runs on CPU,
  and each clip contributes one (SEQ_LEN x 63) sample per signer.
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
from src.gestures import normalize_landmarks  # noqa: E402
from src.hand_tracker import HandTracker  # noqa: E402

DEFAULT_MSASL_DIR = r"C:\Users\ASUS\Downloads\MS-ASL\MS-ASL"
CLIPS_DIR = os.path.join(ROOT, "data", "msasl_clips")
PLAN_PATH = os.path.join(CLIPS_DIR, "plan.json")


def load_annotations():
    """Merge train+val+test annotation lists."""
    items = []
    for split in ("train", "val", "test"):
        path = os.path.join(DEFAULT_MSASL_DIR, f"MSASL_{split}.json")
        if os.path.exists(path):
            with open(path) as f:
                items.extend(json.load(f))
            print(f"loaded {split}: {len(items)} total annotations")
    return items


def stage_plan(num_words):
    items = load_annotations()
    if not items:
        sys.exit("No MS-ASL json found at " + DEFAULT_MSASL_DIR)

    counts = {}
    for it in items:
        counts[it["text"]] = counts.get(it["text"], 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:num_words]
    chosen = [w for w, _ in top]
    print(f"\nSelected {len(chosen)} words (most samples first):")
    print("  " + ", ".join(chosen))

    keep = set(chosen)
    plan = [it for it in items if it["text"] in keep]
    os.makedirs(CLIPS_DIR, exist_ok=True)
    with open(PLAN_PATH, "w") as f:
        json.dump(plan, f)
    print(f"\nPlan written -> {PLAN_PATH} ({len(plan)} clips)")
    print("Next:  python scripts/msasl_prepare.py fetch")


def _yt_url(url):
    return url if url.startswith("http") else "https://" + url


FFMPEG_EXE = os.path.join(ROOT, "tools", "ffmpeg.exe")


DEAD_PATH = os.path.join(CLIPS_DIR, "dead.json")


def _load_dead():
    if os.path.exists(DEAD_PATH):
        try:
            with open(DEAD_PATH) as f:
                return set(json.load(f))
        except Exception:
            pass
    return set()


def _save_dead(dead):
    try:
        os.makedirs(CLIPS_DIR, exist_ok=True)
        with open(DEAD_PATH, "w") as f:
            json.dump(sorted(dead), f)
    except Exception:
        pass


def _download_one(job):
    """Worker: download a single planned clip. Returns (status, word, idx)."""
    i, it = job
    out = os.path.join(CLIPS_DIR, f"{it['text'].replace(' ', '_')}__{i}.mp4")
    if os.path.exists(out) and os.path.getsize(out) > 1024:
        return ("had", it["text"], i)
    if i in _load_dead():
        return ("dead", it["text"], i)
    cmd = [
        sys.executable, "-m", "yt_dlp", _yt_url(it["url"]),
        "--download-sections", f"*{it['start_time']}-{it['end_time']}",
        "-f", "b[height<=480]/bv*[height<=480]+ba/b",
        "-o", out, "--quiet", "--no-warnings", "--no-part",
    ]
    if os.path.exists(FFMPEG_EXE):
        cmd += ["--ffmpeg-location", FFMPEG_EXE]
    # Try cookies from every installed browser, then anonymous.
    # (Cookie DBs are locked while the browser runs - closing it helps.)
    variants = [cmd + ["--cookies-from-browser", b]
                for b in ("edge", "chrome", "firefox", "brave")]
    variants.append(cmd)
    try:
        for attempt in variants:
            subprocess.run(attempt, check=True, timeout=240)
            if os.path.exists(out) and os.path.getsize(out) > 1024:
                return ("ok", it["text"], i)
        dead = _load_dead()
        dead.add(i)
        _save_dead(dead)
        return ("fail", it["text"], i)
    except Exception:
        # remove zero-byte/partial leftovers so future runs can retry
        for leftover in (out, out + ".part"):
            try:
                if os.path.exists(leftover) and os.path.getsize(leftover) < 1024:
                    os.remove(leftover)
            except OSError:
                pass
        dead = _load_dead()
        dead.add(i)
        _save_dead(dead)
        return ("fail", it["text"], i)


def stage_fetch(max_clips=10**9, workers=8):
    """Download planned clips in parallel via yt-dlp."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    with open(PLAN_PATH) as f:
        plan = json.load(f)
    todo = [(i, it) for i, it in enumerate(plan)][:max_clips]

    ok = had = fail = dead = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_download_one, job) for job in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            status, _word, _i = fut.result()
            if status == "ok":
                ok += 1
            elif status == "had":
                had += 1
            elif status == "dead":
                dead += 1
            else:
                fail += 1
            if n % 50 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] new:{ok} had:{had} "
                      f"known-dead:{dead} fail:{fail}", flush=True)
    print(f"\nDownloaded now: {ok}   already present: {had}   "
          f"unavailable: {fail + dead}")


def stage_extract(max_per_word):
    """Extract landmark sequences from local clips into data/raw_seq."""
    from collections import defaultdict

    with open(PLAN_PATH) as f:
        plan = json.load(f)

    by_word = defaultdict(list)
    for idx, it in enumerate(plan):
        path = os.path.join(CLIPS_DIR, f"{it['text'].replace(' ', '_')}__{idx}.mp4")
        if os.path.exists(path):
            by_word[it["text"]].append((path, it))

    os.makedirs(config.RAW_SEQ_DIR, exist_ok=True)
    tracker = HandTracker(det_conf=0.5, track_conf=0.4)

    for word, entries in sorted(by_word.items()):
        out_path = os.path.join(config.RAW_SEQ_DIR,
                                word.replace(" ", "_").upper() + ".npy")
        existing = []
        if os.path.exists(out_path):
            arr = np.load(out_path)
            existing = [s for s in arr]
        slots = max_per_word - len(existing)
        if slots <= 0:
            continue

        added = []
        for path, meta in entries[:slots * 2]:
            if len(added) >= slots:
                break
            cap = cv2.VideoCapture(path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total < config.SEQ_LEN:
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(meta.get("start", 0)))
            seq = []
            while len(seq) < config.SEQ_LEN:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.resize(frame, (640, 360))
                lms, _ = tracker.process(frame)
                if lms is not None:
                    seq.append(normalize_landmarks(lms))
            cap.release()
            if len(seq) == config.SEQ_LEN:
                added.append(np.stack(seq))
                print(f"{word}: +1 sample ({len(added) + len(existing)}"
                      f"/{max_per_word})")

        if added:
            all_s = np.stack(list(existing) + added).astype(np.float32)
            np.save(out_path, all_s)
            print(f"saved {len(all_s)} sequences -> {out_path}")

    tracker.close()
    print("\nDone. Now run:  py main.py train")


def _seq_stats():
    words, seqs = 0, 0
    if os.path.isdir(config.RAW_SEQ_DIR):
        for fp in os.listdir(config.RAW_SEQ_DIR):
            if fp.endswith(".npy"):
                try:
                    seqs += int(len(np.load(os.path.join(config.RAW_SEQ_DIR, fp))))
                    words += 1
                except Exception:
                    pass
    return words, seqs


def _clips_count():
    return len([f for f in os.listdir(CLIPS_DIR) if f.endswith(".mp4")])


def stage_all(workers=10, max_per_word=12, max_rounds=50):
    """Fully autonomous finisher: fetch -> extract -> train, repeatedly.

    Stops when a full fetch pass adds zero new clips (everything left is a
    dead link) or after max_rounds safety limit.
    """
    from src.train import run_train

    for round_no in range(1, max_rounds + 1):
        print(f"\n===== ROUND {round_no} | clips on disk: "
              f"{_clips_count()} =====", flush=True)
        before = _clips_count()
        stage_fetch(workers=workers)
        added = _clips_count() - before

        print("\n----- extracting landmarks -----", flush=True)
        stage_extract(max_per_word)
        words, seqs = _seq_stats()
        print(f"vocabulary now: {words} words / {seqs} sequences", flush=True)

        print("----- training models -----", flush=True)
        run_train()

        if added == 0:
            print("\nNo new downloadable clips remain. Pipeline complete.")
            break
    print("\nALL DONE - restart web_server.py and refresh the site.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MS-ASL preparation pipeline")
    sub = ap.add_subparsers(dest="stage", required=True)
    p1 = sub.add_parser("plan")
    p1.add_argument("--words", type=int, default=50,
                    help="how many word classes to include")
    p_fetch = sub.add_parser("fetch")
    p_fetch.add_argument("--max-clips", type=int, default=0,
                         help="limit clips this run (0 = all planned)")
    p_fetch.add_argument("--workers", type=int, default=8,
                         help="parallel downloads (default 8)")
    p3 = sub.add_parser("extract")
    p3.add_argument("--max-per-word", type=int, default=12)
    p_all = sub.add_parser("all",
                           help="autonomous fetch+extract+train until done")
    p_all.add_argument("--workers", type=int, default=10)
    p_all.add_argument("--max-per-word", type=int, default=12)
    args = ap.parse_args()

    if args.stage == "plan":
        stage_plan(args.words)
    elif args.stage == "fetch":
        stage_fetch(max_clips=args.max_clips or 10**9, workers=args.workers)
    elif args.stage == "extract":
        stage_extract(args.max_per_word)
    else:
        stage_all(workers=args.workers,
                  max_per_word=args.max_per_word)