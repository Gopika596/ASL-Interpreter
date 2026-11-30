#!/usr/bin/env python
"""Experiment 5, Batch 1: build a deterministic fetch plan.

Planning only. This module performs **no download, no extraction, no training and
no evaluation**, and it opens no test array. It reads the recovery ledger's
artifacts plus the local MS-ASL metadata, and writes a plan that a *future,
separately authorised* fetch step could execute.

Selection rule
--------------
Exactly the first 50 records of the recovery ledger's ``recovery_queue`` that
carry ``priority_tier == 0``, **in the ledger's own queue order**. Nothing is
reordered, reweighted, substituted or invented. The ledger's signer-round-robin
ordering is already the diversity ordering, so preserving it is what makes any
prefix of this batch worth fetching.

Why the ledger's queue order is kept verbatim
---------------------------------------------
Tier 0 is ordered by ``(extracted_signers_in_class, -new_signers_available,
extracted_files_in_class, class_directory, signer_round, signer_id,
record_id)``. Within a class that means signer round-robin, which is what we
want. *Across* classes it means the queue exhausts one class before moving on,
so a 50-record prefix covers fewer classes than a naive round-robin over classes
would. That is a property of the approved queue, so it is reported rather than
silently corrected - rebalancing is a decision for the reviewer, not this module.

Usage
-----
    python -m ml_pipeline.training.experiment5.build_batch1_plan
    python -m ml_pipeline.training.experiment5.build_batch1_plan --print-commands
    python -m ml_pipeline.training.experiment5.build_batch1_plan --verify-determinism
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
MSASL = Path(r"C:/Users/ASUS/Downloads/MS-ASL/MS-ASL")
CLIPS = ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips"
EXP100 = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
FFMPEG_BIN = ROOT / "tools" / "ffmpeg" / "ffmpeg-9.0.1-essentials_build" / "bin"

BATCH_SIZE = 50
TARGET_TIER = 0

#: Recorded in the plan so no reader mistakes a plan for a result.
RETRIEVAL_CAVEAT = (
    "Retrieval is not guaranteed. Across all logged historical fetch batches the "
    "failure rate was 57.6% (1481 of 2571 attempts), so a large share of these "
    "records is expected to be unavailable. Nothing in this plan has been "
    "requested, and no availability has been tested."
)


def ordinal(n: int) -> str:
    """1 -> 1st, 2 -> 2nd, 11 -> 11th. Used in human-readable plan strings."""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ordinal(n: int) -> str:
    """1 -> 1st, 2 -> 2nd, 11 -> 11th. Used in human-readable plan strings."""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def rel(p: Path) -> str:
    return Path(p).resolve().relative_to(ROOT).as_posix()


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Inputs                                                                        #
# --------------------------------------------------------------------------- #
def load_queue(path: Path) -> list:
    """The ledger queue, in the ledger's own order. Order is authoritative."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ranks = [int(r["priority_rank"]) for r in rows]
    if ranks != sorted(ranks):
        raise SystemExit("recovery_queue.csv is not in priority_rank order")
    return rows


def load_review(path: Path) -> list:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_round_index(path: Path) -> dict:
    """record_id -> signer_round_in_class, from the queue's JSON sibling.

    The CSV is the authoritative *order*; the round index only exists in the
    JSON. Reading it from there, and cross-checking the two orders agree, keeps
    the CSV authoritative without dropping the field that explains why a record
    sits where it does.
    """
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {r["record_id"]: r.get("signer_round_in_class") for r in data}


def load_ledger_paths(path: Path) -> dict:
    """record_id -> list of local paths, from the ledger's file inventory."""
    if not path.is_file():
        return {}
    out = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["record_id"]].append(r["local_path"])
    return dict(out)


def video_id_of(url) -> str | None:
    """Extract the YouTube video id.

    A naive ``split("v=")[-1]`` is wrong: MS-ASL URLs sometimes carry a
    ``&t=3s`` start-time parameter, which would yield ``id&t=3s`` and split one
    video into two phantom groups in the plan.
    """
    if not url:
        return None
    m = re.search(r"(?:watch\?v=|youtu\.be/)([A-Za-z0-9_\-]{6,})", str(url))
    return m.group(1) if m else None


def load_msasl_train() -> dict:
    """record_id -> raw MS-ASL record, for geometry the queue does not carry.

    The ledger's queue holds the URL, video id and time window but not the frame
    geometry, and `width`/`height`/`fps` are required by the plan spec. They are
    read from the same metadata the ledger validated against, joined through the
    same verified record-id convention, so the two artifacts cannot disagree.
    """
    ann = json.loads((MSASL / "MSASL_train.json").read_text(encoding="utf-8"))
    out = {}
    for i, item in enumerate(ann):
        if item["label"] >= 100:
            continue
        out[f"train_{i:06d}_c{item['label']:03d}"] = item
    return out


# --------------------------------------------------------------------------- #
# Plan                                                                          #
# --------------------------------------------------------------------------- #
def select(ledger_rows: list, size: int = BATCH_SIZE) -> list:
    tier = [r for r in ledger_rows if int(r["priority_tier"]) == TARGET_TIER]
    if len(tier) < size:
        raise SystemExit(f"only {len(tier)} tier-{TARGET_TIER} records available")
    return tier[:size]


def build_plan(sel: list, meta: dict, review: list, local: dict,
               rounds: dict) -> list:
    review_ids = {r["record_id"] for r in review}
    plan = []
    batch_pos = Counter()
    for n, r in enumerate(sel, start=1):
        rid = r["record_id"]
        m = meta.get(rid)
        if m is None:
            raise SystemExit(f"{rid} does not resolve in MSASL_train.json")
        gl = m.get("text") or r["gloss"]
        ext_files = int(r["extracted_files_in_class"])
        ext_signers = int(r["extracted_signers_in_class"])
        avail_signers = int(r["available_signers_in_class"])
        batch_pos[r["class_directory"]] += 1
        pos = batch_pos[r["class_directory"]]
        clip_path = f"ml_pipeline/datasets/raw/msasl100/clips/train/{r['class_directory']}/{rid}.mp4"
        npy_path = (f"ml_pipeline/datasets/processed/exp_100/train/official/"
                    f"{r['class_directory']}/{rid}.npy")
        plan.append({
            "selection_rank": n,
            "source_priority_rank": int(r["priority_rank"]),
            "priority_tier": int(r["priority_tier"]),
            "record_id": rid,
            "class_directory": r["class_directory"],
            "gloss": gl,
            "org_text": m.get("org_text"),
            "msasl_label": int(m["label"]),
            "signer_id": int(r["signer_id"]) if r["signer_id"] not in ("", None) else None,
            "signer_round_in_class": rounds.get(rid),
            "source_video_id": video_id_of(m.get("url")),
            "ledger_source_video_id": r["source_video_id"],
            "source_video_url": m.get("url"),
            "start_time": float(m["start_time"]),
            "end_time": float(m["end_time"]),
            "duration_seconds": round(float(m["end_time"]) - float(m["start_time"]), 6),
            "frame_start": m.get("start"),
            "frame_end": m.get("end"),
            "width": m.get("width"),
            "height": m.get("height"),
            "fps": m.get("fps"),
            "geometry_known": None not in (m.get("width"), m.get("height"), m.get("fps")),
            # current local coverage, from the ledger queue and file inventory
            "extracted_files_in_class_now": ext_files,
            "extracted_signers_in_class_now": ext_signers,
            "available_records_in_class": int(r["available_records_in_class"]),
            "available_signers_in_class": avail_signers,
            "new_signers_available_in_class": int(r["new_signers_available_in_class"]),
            "source_video_already_extracted": r["source_video_already_extracted"] == "True",
            "record_already_on_disk": rid in local,
            "record_in_review_list": rid in review_ids,
            "local_paths_if_present": local.get(rid, []),
            # intended outputs
            "intended_clip_path": clip_path,
            "intended_landmark_path": npy_path,
            "intended_clip_exists_now": (ROOT / clip_path).is_file(),
            "intended_landmark_exists_now": (ROOT / npy_path).is_file(),
            # rationale
            "selection_reason": (
                f"Tier 0: {r['priority_reason']}. Rank {r['priority_rank']} in the "
                f"recovery queue, selected as batch position {n}. Ledger order is "
                f"preserved verbatim; signer round-robin places this at round "
                f"{rounds.get(rid)} for this signer within "
                f"{r['class_directory']}."),
            "batch_position_in_class": pos,
            "expected_coverage_contribution": (
                f"Conditional on successful retrieval and extraction only, and "
                f"counting the {pos - 1} earlier Batch 1 record(s) for "
                f"{r['class_directory']} as also succeeding: this would become "
                f"training example #{ext_files + pos} of {r['class_directory']} "
                f"(currently {ext_files} before Batch 1) and, if its signer "
                f"{r['signer_id']} is not among them, the "
                f"{ordinal(ext_signers + 1)} distinct signer for that class "
                f"(currently {ext_signers} of {avail_signers} available)."),
            "retrieval_expected": False,
            "retrieval_caveat": RETRIEVAL_CAVEAT,
        })
    return plan


def video_groups(plan: list) -> list:
    """Group the batch by source video.

    Repeated videos are not an error: MS-ASL annotates several signs inside one
    video. Grouping lets a later fetch download each video once and cut every
    requested window locally, instead of re-downloading the same file per record.
    """
    by = defaultdict(list)
    for p in plan:
        by[(p["source_video_key"] if "source_video_key" in p
            else p["source_video_url"], p["source_video_id"])].append(p)
    groups = []
    for (url, vid), members in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        members = sorted(members, key=lambda m: m["selection_rank"])
        clip_paths = [m["intended_clip_path"] for m in members]
        groups.append({
            "group_index": len(groups) + 1,
            "source_video_id": vid,
            "source_video_url": members[0]["source_video_url"],
            "record_count": len(members),
            "record_ids": [m["record_id"] for m in members],
            "classes": sorted({m["class_directory"] for m in members}),
            "signers": sorted({m["signer_id"] for m in members
                               if m["signer_id"] is not None}),
            "windows": [{"record_id": m["record_id"],
                         "start_time": m["start_time"], "end_time": m["end_time"],
                         "start": m["frame_start"], "end": m["frame_end"],
                         "fps": m["fps"], "duration_seconds": m["duration_seconds"],
                         "intended_clip_path": m["intended_clip_path"],
                         "intended_landmark_path": m["intended_landmark_path"]}
                        for m in members],
            "intended_clip_paths": clip_paths,
            "clips_already_on_disk": sum(
                1 for m in members if m["intended_clip_exists_now"]),
            "note": ("multiple annotated windows in one source video; fetch the "
                     "video once and cut each window locally"
                     if len(members) > 1 else "single window"),
        })
    return groups


def video_cache_path(video_id: str) -> Path:
    """Where the whole video is cached before windows are cut from it.

    Deliberately outside the class directories: one video can carry windows for
    more than one class, and a cache file must never be mistaken for a clip.
    """
    return CLIPS / "_video_cache" / f"{video_id}.mp4"


def normalized_url(url: str) -> str:
    """MS-ASL stores some YouTube URLs without a scheme.

    yt-dlp tolerates that, but a scheme-less URL is ambiguous enough that the
    plan should not depend on it. The original is preserved in the plan record.
    """
    u = (url or "").strip()
    if u and not u.lower().startswith(("http://", "https://")):
        u = "https://" + u
    return u


def ytdlp_command(g: dict) -> str:
    """Whole-video fetch for a group; windows are cut locally with ffmpeg."""
    out = video_cache_path(g["source_video_id"])
    return (
        f'python -m yt_dlp --ffmpeg-location "{FFMPEG_BIN}" '
        f'"{normalized_url(g["source_video_url"])}" '
        f'--format "bv*[height<=480]+ba/b[height<=480]" '
        f'--merge-output-format mp4 --no-playlist --no-part --no-warnings '
        f'--socket-timeout 60 --retries 1 --fragment-retries 1 --quiet '
        f'--output "{out}"'
    )


def ffmpeg_commands(g: dict) -> list:
    """One local cut per window.

    Two deliberate choices:

    * Windows come from the MS-ASL metadata **seconds**, not from a frame index
      converted at some assumed fps, so no round-trip error is introduced. The
      frame indices are still recorded in the plan for cross-checking.
    * The cut **re-encodes** instead of using ``-c copy``. Stream copying snaps
      to the nearest keyframe, which would silently shift the window and corrupt
      the very annotation the ledger was built to honour. This experiment's
      windows are 1-9.5 s, so the extra time is acceptable.
    """
    cache = video_cache_path(g["source_video_id"])
    return [
        f'ffmpeg -nostdin -y -ss {w["start_time"]:.3f} -to {w["end_time"]:.3f} '
        f'-i "{cache}" -an -c:v libx264 -preset veryfast -crf 23 '
        f'"{ROOT / w["intended_clip_path"]}"'
        for w in g["windows"]
    ]


def batch_findings(plan: list, groups: list) -> dict:
    vids = Counter(p["source_video_id"] for p in plan)
    repeated = {v: c for v, c in sorted(vids.items()) if c > 1}
    windows = Counter((p["source_video_id"], p["start_time"], p["end_time"])
                      for p in plan)
    dup_windows = {k: c for k, c in sorted(windows.items()) if c > 1}
    signers = Counter(p["signer_id"] for p in plan)
    return {
        "records": len(plan),
        "unique_source_videos": len(vids),
        "unique_video_downloads_needed": len(vids),
        "repeated_source_video_ids": repeated,
        "repeated_source_video_note": (
            f"{len(repeated)} video ids appear more than once, accounting for "
            f"{len(plan) - len(vids)} of the {len(plan)} records. Every "
            f"(video, start, end) window is unique, so these are distinct "
            f"annotations of one video, not duplicate records."),
        "duplicate_windows_in_batch": dup_windows,
        "duplicate_windows_count": len(dup_windows),
        "unique_signers": len([s for s in signers if s is not None]),
        "signer_repeats": {str(s): c for s, c in sorted(signers.items())
                           if c > 1 and s is not None},
        "classes_covered": dict(sorted(Counter(p["class_directory"] for p in plan).items())),
        "tier0_classes_total_available": 6,
        "tier0_classes_covered_by_this_batch": len(
            {p["class_directory"] for p in plan}),
        "class_concentration_discrepancy": (
            "This batch covers "
            f"{len({p['class_directory'] for p in plan})} of the 6 Tier 0 classes "
            "because the approved queue orders Tier 0 by class before moving on. "
            "Reaching all 6 would need at least 147 records, the full Tier 0 "
            "population. Not corrected here: requirement is to preserve ledger "
            "order."),
        "records_already_on_disk": sum(1 for p in plan if p["record_already_on_disk"]),
        "records_in_review_list": sum(1 for p in plan if p["record_in_review_list"]),
        "records_missing_geometry": sum(1 for p in plan if not p["geometry_known"]),
        "signer_unknown": sum(1 for p in plan if p["signer_id"] is None),
    }


# --------------------------------------------------------------------------- #
# Validation                                                                    #
# --------------------------------------------------------------------------- #
def validate(plan: list, groups: list, ledger_rows: list, findings: dict) -> dict:
    checks = []

    def chk(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    chk("exactly_50_records", len(plan) == BATCH_SIZE, f"{len(plan)} records")
    chk("record_ids_unique", len({p["record_id"] for p in plan}) == BATCH_SIZE,
        f"{len({p['record_id'] for p in plan})} unique record ids")
    chk("all_from_tier_0", all(p["priority_tier"] == TARGET_TIER for p in plan),
        f"all {len(plan)} records carry priority_tier={TARGET_TIER}")
    chk("no_review_list_records",
        not any(p["record_in_review_list"] for p in plan),
        "the ledger routed 0 records to review, so none can appear here")

    tier_src = [r for r in ledger_rows if int(r["priority_tier"]) == TARGET_TIER]
    expect_ids = [r["record_id"] for r in tier_src[:BATCH_SIZE]]
    got_ids = [p["record_id"] for p in plan]
    chk("preserves_source_queue_order", got_ids == expect_ids,
        "selected record ids equal the first 50 Tier 0 rows of "
        "recovery_queue.csv, in order")
    chk("source_priority_ranks_preserved",
        [p["source_priority_rank"] for p in plan]
        == [int(r["priority_rank"]) for r in tier_src[:BATCH_SIZE]],
        "source_priority_rank mirrors the ledger exactly")
    chk("selection_ranks_dense", [p["selection_rank"] for p in plan]
        == list(range(1, BATCH_SIZE + 1)), "selection_rank is 1..50 with no gaps")

    chk("nothing_substituted_or_invented",
        all(p["record_id"] in {r["record_id"] for r in ledger_rows} for p in plan),
        "every selected id exists in the recovery ledger")
    chk("no_record_already_on_disk",
        not any(p["record_already_on_disk"] for p in plan),
        "no planned record is already present locally")
    chk("all_required_fields_present",
        all(p[k] is not None for p in plan for k in
            ("record_id", "gloss", "signer_id", "source_video_id",
             "source_video_url", "start_time", "end_time", "width", "height",
             "fps", "intended_clip_path", "intended_landmark_path",
             "selection_reason", "expected_coverage_contribution")),
        "record id, gloss, signer, video id/url, window, w/h/fps, intended "
        "paths, reason and expected contribution are all populated")
    chk("geometry_resolved_from_metadata",
        not any(not p["geometry_known"] for p in plan),
        f"0 of {len(plan)} records missing width/height/fps")
    chk("signer_known_for_all", findings["signer_unknown"] == 0,
        "every planned record resolves to a signer id")

    chk("no_duplicate_windows_in_batch", findings["duplicate_windows_count"] == 0,
        f"{findings['duplicate_windows_count']} duplicate "
        f"(video, start, end) windows inside the batch")
    chk("video_groups_cover_every_record",
        sum(g["record_count"] for g in groups) == BATCH_SIZE
        and len({r for g in groups for r in g["record_ids"]}) == BATCH_SIZE,
        f"{len(groups)} video groups covering all {BATCH_SIZE} records once")
    chk("no_duplicate_windows_within_a_video_group",
        all(len({(w["start_time"], w["end_time"]) for w in g["windows"]})
            == len(g["windows"]) for g in groups),
        "within every group each window is distinct")

    chk("no_retrieval_claimed_as_guaranteed",
        all(p["retrieval_expected"] is False and p["retrieval_caveat"]
            for p in plan),
        "every record carries retrieval_expected=false and the link-rot caveat")
    chk("intended_paths_are_in_the_expected_layout",
        all(p["intended_clip_path"].startswith(
            "ml_pipeline/datasets/raw/msasl100/clips/train/")
            and p["intended_landmark_path"].startswith(
                "ml_pipeline/datasets/processed/exp_100/train/official/")
            for p in plan),
        "clip paths follow raw/msasl100/clips/train/<CLASS>/<record_id>.mp4 and "
        "landmark paths follow processed/exp_100/train/official/<CLASS>/<record_id>.npy")
    chk("no_intended_output_already_exists",
        not any(p["intended_clip_exists_now"] or p["intended_landmark_exists_now"]
                for p in plan),
        "no planned destination is already occupied")
    chk("train_split_only", all(p["record_id"].startswith("train_") for p in plan),
        "the batch is train-only; no val or test record is planned")

    chk("video_ids_match_the_ledger",
        all(p["source_video_id"] == p["ledger_source_video_id"] for p in plan),
        "independently parsed video ids agree with the ledger's own column for "
        "all 50 records (catches URLs carrying &t= parameters)")
    chk("commands_have_no_parent_dir_traversal",
        all(".." not in g["ytdlp_command"] and
            not any(".." in c for c in g["ffmpeg_commands"]) for g in groups),
        "no emitted command path contains '..'")
    chk("cut_commands_re_encode_not_stream_copy",
        all("-c copy" not in c for g in groups for c in g["ffmpeg_commands"]),
        "every cut re-encodes; -c copy would snap to a keyframe and shift the "
        "annotated window")
    chk("command_paths_are_absolute_and_share_one_cache_root",
        all((ROOT / w["intended_clip_path"]).is_absolute()
            and str(video_cache_path(g["source_video_id"])) in g["ffmpeg_commands"][0]
            for g in groups for w in g["windows"]),
        "every emitted path is absolute and resolves to the same cache root, so "
        "the commands do not depend on the working directory")
    chk("download_urls_are_absolute",
        all(g["ytdlp_command"].split('"')[3].lower().startswith("http")
            for g in groups),
        "scheme-less MS-ASL URLs are normalised to https before use")
    chk("video_ids_are_clean",
        all(p["source_video_id"] and re.fullmatch(r"[A-Za-z0-9_\-]+",
                                                  p["source_video_id"])
            for p in plan),
        "no video id carries a URL query fragment")

    return {"all_passed": all(c["pass"] for c in checks), "checks": checks,
            "failed_checks": [c["check"] for c in checks if not c["pass"]]}


# --------------------------------------------------------------------------- #
# Output                                                                        #
# --------------------------------------------------------------------------- #
PLAN_FIELDS = [
    "selection_rank", "source_priority_rank", "priority_tier", "record_id",
    "class_directory", "gloss", "msasl_label", "signer_id",
    "signer_round_in_class", "source_video_id", "source_video_url", "start_time",
    "end_time", "duration_seconds", "frame_start", "frame_end", "width", "height",
    "fps", "extracted_files_in_class_now", "extracted_signers_in_class_now",
    "available_records_in_class", "available_signers_in_class",
    "new_signers_available_in_class", "source_video_already_extracted",
    "intended_clip_path", "intended_landmark_path", "intended_clip_exists_now",
    "intended_landmark_exists_now", "record_already_on_disk",
    "selection_reason", "expected_coverage_contribution",
]


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def write_csv(path: Path, rows: list, fields: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ledger_rows = load_queue(LEDGER / "recovery_queue.csv")
    review = load_review(LEDGER / "recovery_review.csv")
    local = load_ledger_paths(LEDGER / "file_ledger.csv")
    rounds = load_round_index(LEDGER / "recovery_queue.json")
    meta = load_msasl_train()

    sel = select(ledger_rows)
    plan = build_plan(sel, meta, review, local, rounds)
    for p in plan:                       # used only for grouping
        p["source_video_key"] = (p["source_video_url"] or "").split("watch?v=")[-1]
    groups = video_groups(plan)
    for g in groups:
        g["ytdlp_command"] = ytdlp_command(g)
        g["ffmpeg_commands"] = ffmpeg_commands(g)
    findings = batch_findings(plan, groups)
    report = validate(plan, groups, ledger_rows, findings)

    write_json(out / "batch1_plan.json", plan)
    write_csv(out / "batch1_plan.csv", plan, PLAN_FIELDS)
    write_json(out / "batch1_video_groups.json", groups)
    write_csv(out / "batch1_video_groups.csv",
              [{k: g[k] for k in ("group_index", "source_video_id", "record_count",
                                  "classes", "signers", "record_ids",
                                  "clips_already_on_disk")}
               for g in groups], ["group_index", "source_video_id", "record_count",
                                  "classes", "signers", "record_ids",
                                  "clips_already_on_disk"])
    write_json(out / "batch1_findings.json", findings)
    return {"plan": plan, "groups": groups, "findings": findings,
            "validation": report, "out": out, "ledger_rows": ledger_rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--print-commands", action="store_true",
                    help="dry run: print the fetch/extract commands, execute none")
    ap.add_argument("--verify-determinism", action="store_true")
    args = ap.parse_args()

    if args.print_commands:
        res = build(Path(tempfile.mkdtemp(prefix="batch1_dry_")))
        for g in res["groups"]:
            print(f"# group {g['group_index']}: {g['source_video_id']} "
                  f"({g['record_count']} clip(s), classes={','.join(g['classes'])})")
            print(g["ytdlp_command"])
            for c in g["ffmpeg_commands"]:
                print(c)
        print(f"\n# {len(res['groups'])} downloads, "
              f"{sum(g['record_count'] for g in res['groups'])} clips. "
              f"DRY RUN - nothing was executed.")
        shutil.rmtree(res["out"], ignore_errors=True)
        return 0

    out = args.out.resolve()
    print("EXPERIMENT 5  Batch 1 fetch plan", flush=True)
    print(f"  ledger  : {LEDGER}", flush=True)
    print(f"  output  : {out}", flush=True)
    res = build(out)
    plan, groups, f, report = res["plan"], res["groups"], res["findings"], res["validation"]

    manifest = {
        "experiment": "experiment5_batch1_fetch_plan",
        "milestone": "planning only - no download, no extraction, no training",
        "ledger_source": rel(LEDGER),
        "batch_size": BATCH_SIZE,
        "target_priority_tier": TARGET_TIER,
        "selection_rule": ("first 50 records of recovery_queue.csv with "
                           "priority_tier == 0, in ledger queue order"),
        "downloads_performed": 0,
        "extractions_performed": 0,
        "models_trained": 0,
        "test_arrays_read": 0,
        "existing_artifacts_modified": False,
        "retrieval_expected": False,
        "retrieval_caveat": RETRIEVAL_CAVEAT,
        "dry_run_command": ("python -m ml_pipeline.training.experiment5."
                            "build_batch1_plan --print-commands"),
        "intended_output_paths": {
            "clip_root": rel(CLIPS) + "/train/<CLASS>/<record_id>.mp4",
            "landmark_root": rel(EXP100) + "/train/official/<CLASS>/<record_id>.npy",
            "clip_paths": [p["intended_clip_path"] for p in plan],
            "landmark_paths": [p["intended_landmark_path"] for p in plan],
        },
        "intended_command_counts": {
            "video_downloads": len(groups),
            "local_window_cuts": sum(len(g["windows"]) for g in groups),
            "note": ("one download per distinct source video, then a local cut "
                     "per window; 50 records need only "
                     f"{len(groups)} downloads"),
        },
        "fetcher_status": {
            "committed_fetcher_for_this_layout": False,
            "detail": ("No committed script fetches the "
                       "raw/msasl100/clips/{split}/{CLASS}/{record_id}.mp4 "
                       "layout. ml_pipeline/training/day6/acquire.py drives "
                       "yt-dlp but writes the acquisition raw directory with a "
                       "different naming scheme. The commands in "
                       "batch1_video_groups.json are therefore the intended "
                       "invocations, and a fetcher that honours them still has "
                       "to be authorised and written."),
            "section_arithmetic": ("windows use MS-ASL metadata seconds "
                                   "directly, not a frame->second conversion, "
                                   "so no fps round-trip error is introduced"),
        },
        "findings": f,
        "validation": report,
        "artifacts": sorted(p.name for p in out.iterdir() if p.is_file()),
    }
    write_json(out / "batch1_manifest.json", manifest)

    print(f"\n  records planned        {len(plan)}")
    print(f"  classes covered        {dict(f['classes_covered'])}")
    print(f"  distinct signers       {f['unique_signers']}")
    print(f"  distinct videos        {f['unique_video_downloads_needed']} "
          f"(for {f['records']} clips)")
    print(f"  repeated video ids     {f['repeated_source_video_ids']}")
    print(f"  duplicate windows      {f['duplicate_windows_count']}")
    print(f"  records already on disk {f['records_already_on_disk']}")
    print(f"  tier0 classes in batch  {f['tier0_classes_covered_by_this_batch']}"
          f" of {f['tier0_classes_total_available']}")

    if args.verify_determinism:
        sig = {}
        for tag in ("a", "b"):
            tmp = Path(tempfile.mkdtemp(prefix=f"batch1_{tag}_"))
            build(tmp)
            sig[tag] = {p.name: sha256_file(p) for p in sorted(tmp.iterdir())
                        if p.is_file()}
            shutil.rmtree(tmp)
        same = sig["a"] == sig["b"]
        report["determinism"] = {"all_passed": same,
                                 "artifacts_compared": sorted(sig["a"]),
                                 "differing": sorted(k for k in sig["a"]
                                                     if sig["a"][k] != sig["b"].get(k))}
        report["all_passed"] = report["all_passed"] and same
        manifest["validation"] = report
        write_json(out / "batch1_manifest.json", manifest)
        print(f"\n  determinism            {'PASS' if same else 'FAIL'} "
              f"({len(sig['a'])} artifacts)")

    n_ok = sum(c["pass"] for c in report["checks"])
    print(f"\n{n_ok}/{len(report['checks'])} validation checks passed")
    if report["failed_checks"]:
        print(f"FAILED: {report['failed_checks']}")
    print(f"\nwrote artifacts to {out}")
    print("NO DOWNLOAD PERFORMED - awaiting review")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())