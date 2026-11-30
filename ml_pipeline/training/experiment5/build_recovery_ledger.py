#!/usr/bin/env python
"""Build the MS-ASL recovery ledger.

Data-management only. This script downloads nothing, trains nothing, evaluates
nothing, and opens no test file. It produces two things:

**Part A - provenance for every file we already have.** Each processed ``.npy``
and each local ``.mp4`` clip is joined to its originating MS-ASL metadata record
(record id, split, gloss, signer, video URL, window, frame geometry) or, for the
191 auxiliary WLASL-derived files, to the project's own auxiliary provenance
table. Fields that cannot be joined are ``null`` with a ``*_known: false``
companion flag. Nothing is inferred.

**Part B - a prioritized recovery queue.** Official *train* records that exist in
the MS-ASL metadata, are not present on disk, and are not already recorded as
dead. They are ranked by how much genuinely new signer diversity they would add,
which is the quantity the provenance investigation identified as the binding
constraint.

Policy boundaries, enforced in code rather than promised in prose
-----------------------------------------------------------------
* **No network access.** The only read outside this repository is the
  already-present local MS-ASL metadata directory.
* **No test file is opened.** Test provenance comes from file names and metadata
  records. Test content hashes and shapes are emitted as ``null`` with
  ``content_hash_known: false`` and an explicit reason, because obtaining them
  would require reading the bytes.
* **Determinism.** Every emitted collection has an explicit total sort key and
  no dependence on dict iteration order or on the filesystem walk order. Two runs
  produce byte-identical artifacts; ``--verify-determinism`` proves it.

Usage
-----
    python -m ml_pipeline.training.experiment5.build_recovery_ledger
    python -m ml_pipeline.training.experiment5.build_recovery_ledger --verify-determinism
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
CLIPS = ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips"
MSASL = Path(r"C:/Users/ASUS/Downloads/MS-ASL/MS-ASL")
MANIFEST = DATA / "manifest.json"
AUX_CSV = ROOT / "ml_pipeline" / "models" / "exp_100_official_aux" / "auxiliary_provenance.csv"
DEAD_JSON = CLIPS / "dead_urls.json"
NURSE_REVIEW = ROOT / "ml_pipeline" / "models" / "final100" / "nurse_label_review_log.json"
ACQ = (ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json",
       ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "acquisition_progress.json")
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"

SPLITS = ("train", "val", "test")
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}
#: Split whose files this script will never open.
NO_OPEN_SPLITS = ("test",)

NO_OPEN_HASH = "withheld_test_policy"
NO_OPEN_SHAPE = "not_read_test_policy"

MSASL_SPLITS = {"train": "MSASL_train.json", "val": "MSASL_val.json",
                "test": "MSASL_test.json"}


# --------------------------------------------------------------------------- #
# Helpers                                                                       #
# --------------------------------------------------------------------------- #
def norm_url(url) -> str:
    """Normalise a video URL to a comparable key.

    The MS-ASL metadata is inconsistent: some records carry
    ``https://www.youtube.com/watch?v=ID`` and others
    ``www.youtube.com/watch?v=ID``. Without this, cross-split overlap counts are
    wrong.
    """
    if not url:
        return ""
    u = str(url).strip().lower()
    u = re.sub(r"^https?://", "", u)
    u = u.replace("youtube.com/watch?v=", "yt:")
    u = re.sub(r"^www\.", "", u)
    return u


def video_id_of(url) -> str:
    if not url:
        return None
    m = re.search(r"(?:watch\?v=|youtu\.be/)([A-Za-z0-9_\-]{6,})", str(url))
    return m.group(1) if m else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record_id_for(split: str, source_index: int, label: int) -> str:
    """Rebuild the project's record id convention.

    Verified in the provenance investigation: ``source_index`` indexes the
    **full** split annotation list, not the labels<100 subset, because
    ``ml_pipeline/preprocessing/prepare_dataset.py:115`` enumerates the full
    annotation list and then filters. Reproduced here from first principles so
    the ledger does not depend on a stored manifest.
    """
    return f"{split}_{source_index:06d}_c{label:03d}"


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT).as_posix())


# --------------------------------------------------------------------------- #
# Metadata loading                                                              #
# --------------------------------------------------------------------------- #
@dataclass
class Metadata:
    classes: list                      # 100 directory names, MS-ASL label order
    label_to_dir: dict                 # msasl label int -> directory name
    records: dict                      # record_id -> record dict
    available: dict                    # split -> {record_id: record}
    notes: list = field(default_factory=list)


def load_metadata(classes: list) -> Metadata:
    """Build the record map for labels<100 from the raw MS-ASL metadata."""
    class_list = json.loads((MSASL / "MSASL_classes.json").read_text(encoding="utf-8"))
    label_to_dir = {i: g.upper() for i, g in enumerate(class_list[:100])}
    missing = [d for d in classes if d not in set(label_to_dir.values())]
    if missing:
        raise SystemExit(f"classes absent from MS-ASL metadata: {missing}")

    records, available = {}, {}
    for split, fname in MSASL_SPLITS.items():
        ann = json.loads((MSASL / fname).read_text(encoding="utf-8"))
        sel = {}
        for source_index, item in enumerate(ann):
            if item["label"] >= 100:
                continue
            rid = record_id_for(split, source_index, item["label"])
            rec = {
                "record_id": rid,
                "split": split,
                "msasl_label": int(item["label"]),
                "gloss": item.get("text"),
                "org_text": item.get("org_text"),
                "class_directory": label_to_dir[item["label"]],
                "signer_id": item.get("signer_id"),
                "source_video_url": item.get("url"),
                "source_video_key": norm_url(item.get("url")),
                "source_video_id": video_id_of(item.get("url")),
                "start_time": item.get("start_time"),
                "end_time": item.get("end_time"),
                "duration_seconds": (round(item["end_time"] - item["start_time"], 6)
                                     if isinstance(item.get("start_time"), (int, float))
                                     and isinstance(item.get("end_time"), (int, float))
                                     else None),
                "width": item.get("width"),
                "height": item.get("height"),
                "fps": item.get("fps"),
                "source_index": source_index,
            }
            rec["signer_known"] = rec["signer_id"] is not None
            rec["url_known"] = bool(rec["source_video_key"])
            rec["window_known"] = rec["start_time"] is not None and rec["end_time"] is not None
            rec["geometry_known"] = None not in (rec["width"], rec["height"], rec["fps"])
            sel[rid] = rec
            records[rid] = rec
        available[split] = sel
    return Metadata(classes, label_to_dir, records, available)


def load_dead() -> dict:
    if not DEAD_JSON.is_file():
        return {}
    return {str(x): True for x in json.loads(DEAD_JSON.read_text(encoding="utf-8"))}


def load_nurse_review() -> dict:
    if not NURSE_REVIEW.is_file():
        return {}
    d = json.loads(NURSE_REVIEW.read_text(encoding="utf-8"))
    return {e["record_id"]: e for e in d.get("log", []) if e.get("record_id")}


def load_auxiliary() -> tuple:
    """Auxiliary provenance table plus any signer ids recoverable for it."""
    if not AUX_CSV.is_file():
        return {}, {}
    rows = {}
    with open(AUX_CSV, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["relative_path"]] = r
    want = {r["video_id"] for r in rows.values()}
    signers = {}
    for p in ACQ:
        if not Path(p).is_file():
            continue
        for it in json.loads(Path(p).read_text(encoding="utf-8")):
            v = str(it.get("video_id"))
            if v in want and it.get("signer_id") is not None:
                signers.setdefault(v, it["signer_id"])
    return rows, signers


# --------------------------------------------------------------------------- #
# Part A: file provenance                                                       #
# --------------------------------------------------------------------------- #
def describe_npy(path: Path, split: str) -> dict:
    """Shape and layout of a processed array.

    Test files are never opened. ``np.load`` is required to read a ``.npy``
    header, so the shape of a test array is left unknown by policy rather than
    filled in. (Experiment 4A's preflight already recorded that all 365 test
    files are raw ``(T, 21, 3)``; that fact is referenced, not re-derived.)
    """
    if split in NO_OPEN_SPLITS:
        return {"shape": None, "shape_known": False, "shape_reason": NO_OPEN_SHAPE,
                "storage_layout": None, "is_prenormalized": None,
                "is_prenormalized_known": False}
    arr = np.load(path, mmap_mode="r")
    try:
        shape = [int(v) for v in arr.shape]
    finally:
        del arr
    layout = ("prenormalized_2d" if len(shape) == 2 and shape[-1] == 63
              else "raw_landmark_3d" if len(shape) == 3 and shape[1:] == [21, 3]
              else "other")
    return {"shape": shape, "shape_known": True, "shape_reason": None,
            "storage_layout": layout,
            "is_prenormalized": layout == "prenormalized_2d",
            "is_prenormalized_known": True}


def build_file_ledger(meta: Metadata, dead: dict, nurse_review: dict,
                      aux_rows: dict, aux_signers: dict) -> list:
    """One ledger row per local file: processed ``.npy`` and raw ``.mp4`` clip."""
    rows = []
    seen_nurse = set()

    # ---- processed .npy ---------------------------------------------------- #
    for split in SPLITS:
        for base, source in (("official", "official"), ("auxiliary", "auxiliary")):
            d = DATA / split / base
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*.npy"), key=lambda p: p.as_posix()):
                relpath = f.relative_to(DATA).as_posix()
                class_dir = f.parent.name
                record_id = f.name[:-4]
                info = describe_npy(f, split)
                row = {
                    "local_path": relpath,
                    "file_name": f.name,
                    "kind": "npy",
                    "split": split,
                    "source_class": source,
                    "class_directory": class_dir,
                    "record_id": record_id,
                    "msasl_record_id": None,
                    "bytes": f.stat().st_size,
                    "content_sha256": None,
                    "content_hash_known": split not in NO_OPEN_SPLITS,
                    "content_hash_reason": (NO_OPEN_HASH if split in NO_OPEN_SPLITS
                                            else None),
                    "provenance_source": None,
                    "msasl_joined": False,
                    "duplicate_of": None,
                }
                if split not in NO_OPEN_SPLITS:
                    row["content_sha256"] = sha256_file(f)

                if source == "official":
                    # The 24 NURSE recovery files carry a `nurse_` filename prefix
                    # that is not part of the MS-ASL record id. The ledger keeps
                    # the on-disk stem as `record_id` for traceability and records
                    # the resolved id separately rather than rewriting the name.
                    msaid = record_id[6:] if record_id.startswith("nurse_") else record_id
                    row["msasl_record_id"] = msaid
                    rec = meta.records.get(msaid)
                    if rec is None:
                        row.update({
                            "provenance_source": "none",
                            "provenance_note": ("record id does not resolve to any "
                                                "MS-ASL labels<100 record"),
                            "signer_id": None, "signer_known": False,
                            "msasl_label": None, "gloss": None,
                            "source_video_url": None, "source_video_key": None,
                            "source_video_id": None,
                            "start_time": None, "end_time": None,
                            "duration_seconds": None, "window_known": False,
                            "width": None, "height": None, "fps": None,
                            "geometry_known": False,
                            "visually_verified": None, "verification_basis": None,
                            "recorded_dead": bool(dead.get(record_id)),
                        })
                    else:
                        row.update({k: rec[k] for k in (
                            "msasl_label", "gloss", "org_text", "signer_id",
                            "signer_known", "source_video_url", "source_video_key",
                            "source_video_id", "start_time", "end_time",
                            "duration_seconds", "window_known", "width", "height",
                            "fps", "geometry_known")})
                        row["msasl_joined"] = True
                        row["provenance_source"] = (
                            "MS-ASL metadata (nurse_ prefix stripped)"
                            if msaid != record_id else "MS-ASL metadata")
                        row["recorded_dead"] = bool(dead.get(record_id))
                        # NURSE was the one class with a per-clip visual review.
                        if record_id.startswith("nurse_"):
                            seen_nurse.add(record_id)
                        if msaid in nurse_review:
                            e = nurse_review[msaid]
                            row["visually_verified"] = bool(e.get("verified", True))
                            row["verification_basis"] = e.get("basis") or (
                                "nurse_label_review_log.json")
                            row["caption_confirmed"] = e.get("caption_confirmed")
                        else:
                            row["visually_verified"] = None
                            row["verification_basis"] = None
                            row["caption_confirmed"] = None
                else:
                    a = aux_rows.get(relpath)
                    if a is None:
                        row.update({
                            "provenance_source": "none",
                            "provenance_note": "no row in auxiliary_provenance.csv",
                            "signer_id": None, "signer_known": False,
                            "source_video_id": None, "source_video_key": None,
                            "source_video_url": None,
                            "auxiliary_corpus": None, "label_basis": None,
                            "visually_verified": None, "verification_basis": None,
                            "recorded_dead": False,
                        })
                    else:
                        sg = aux_signers.get(a["video_id"])
                        row.update({
                            "provenance_source": "project auxiliary_provenance.csv",
                            "signer_id": sg,
                            "signer_known": sg is not None,
                            "source_video_id": a["video_id"],
                            "source_video_key": f"aux:{a['video_id']}",
                            "source_video_url": None,
                            "auxiliary_corpus": a.get("source"),
                            "label_basis": a.get("label_basis"),
                            "whole_video": a.get("whole_video"),
                            "visually_verified": (
                                True if "confirm" in str(a.get("label_basis", "")).lower()
                                else None),
                            "verification_basis": a.get("label_basis"),
                            "recorded_dead": False,
                            "msasl_label": None, "gloss": a.get("filename_gloss"),
                        })
                row.update(info)
                rows.append(row)

    # ---- raw .mp4 clips ---------------------------------------------------- #
    if CLIPS.is_dir():
        for split in SPLITS:
            d = CLIPS / split
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*.mp4"), key=lambda p: p.as_posix()):
                record_id = f.stem
                class_dir = f.parent.name
                rec = meta.records.get(record_id)
                row = {
                    "local_path": rel(f), "file_name": f.name, "kind": "mp4",
                    "split": split, "source_class": "official_clip",
                    "class_directory": class_dir, "record_id": record_id,
                    "msasl_record_id": record_id,
                    "bytes": f.stat().st_size,
                    "content_sha256": None,
                    "content_hash_known": split not in NO_OPEN_SPLITS,
                    "content_hash_reason": (NO_OPEN_HASH if split in NO_OPEN_SPLITS
                                            else None),
                    "shape": None, "shape_known": False,
                    "shape_reason": "video file, not an array",
                    "storage_layout": "mp4",
                    "is_prenormalized": None, "is_prenormalized_known": False,
                    "msasl_joined": rec is not None,
                    "provenance_source": "MS-ASL metadata" if rec else "none",
                    "duplicate_of": None,
                    "recorded_dead": bool(dead.get(record_id)),
                    "visually_verified": None, "verification_basis": None,
                }
                if split not in NO_OPEN_SPLITS:
                    row["content_sha256"] = sha256_file(f)
                if rec is not None:
                    row.update({k: rec[k] for k in (
                        "msasl_label", "gloss", "org_text", "signer_id",
                        "signer_known", "source_video_url", "source_video_key",
                        "source_video_id", "start_time", "end_time",
                        "duration_seconds", "window_known", "width", "height",
                        "fps", "geometry_known")})
                    if record_id in nurse_review:
                        e = nurse_review[record_id]
                        row["visually_verified"] = bool(e.get("verified", True))
                        row["verification_basis"] = e.get("basis")
                else:
                    row.update({"signer_id": None, "signer_known": False,
                                "msasl_label": None, "gloss": None,
                                "source_video_url": None, "source_video_key": None,
                                "source_video_id": None, "start_time": None,
                                "end_time": None, "duration_seconds": None,
                                "window_known": False, "width": None,
                                "height": None, "fps": None, "geometry_known": False})
                rows.append(row)

    rows.sort(key=lambda r: (SPLIT_RANK[r["split"]], r["source_class"],
                             r["class_directory"], r["record_id"], r["kind"]))
    return rows


def mark_duplicates(rows: list) -> dict:
    """Duplicate relationships, by content hash and by source-video window.

    Only files whose content hash is known can be content-deduplicated. Test
    files are excluded rather than assumed unique.
    """
    for r in rows:
        r.setdefault("duplicate_of", None)
    by_hash = defaultdict(list)
    for r in rows:
        if r.get("content_sha256"):
            by_hash[r["content_sha256"]].append(r)
    exact = []
    for h, group in sorted(by_hash.items()):
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda r: (r["local_path"], r["kind"]))
        keeper = ordered[0]
        for other in ordered[1:]:
            other["duplicate_of"] = keeper["local_path"]
            exact.append({
                "sha256": h,
                "kind": "exact_content",
                "kept": keeper["local_path"],
                "duplicate": other["local_path"],
                "same_record_id": keeper["record_id"] == other["record_id"],
                "same_kind": keeper["kind"] == other["kind"],
                "class_directory": keeper["class_directory"],
                "split": keeper["split"],
            })

    windows = defaultdict(list)
    for r in rows:
        if r.get("source_video_key") and r.get("window_known"):
            windows[(r["split"], r["source_video_key"])].append(r)
    window_dupes = []
    for key, group in sorted(windows.items()):
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda r: (r["record_id"], r["kind"],
                                               r["local_path"]))
        for i in range(1, len(ordered)):
            prev, cur = ordered[i - 1], ordered[i]
            window_dupes.append({
                "kind": "same_video_window",
                "split": key[0],
                "source_video_key": key[1],
                "first": prev["record_id"],
                "second": cur["record_id"],
                "identical_window": (prev["start_time"] == cur["start_time"]
                                     and prev["end_time"] == cur["end_time"]),
                "first_path": prev["local_path"], "second_path": cur["local_path"],
            })
    return {"exact_content_duplicates": exact,
            "same_video_window_records": window_dupes,
            "hash_coverage": {
                "files_with_known_hash": sum(1 for r in rows if r.get("content_sha256")),
                "files_without_known_hash": sum(
                    1 for r in rows if not r.get("content_sha256")),
                "without_known_hash_are_all_test": all(
                    r["split"] in NO_OPEN_SPLITS for r in rows
                    if not r.get("content_sha256")),
            }}


# --------------------------------------------------------------------------- #
# Part B: prioritized recovery queue                                            #
# --------------------------------------------------------------------------- #
PRIORITY_TIERS = {
    0: "class has zero extracted official training examples",
    1: "signer not yet represented in this class",
    2: "adds diversity to a class with fewer than 5 extracted signers",
    3: "bulk fill for an adequately covered class",
}


def build_recovery_queue(meta: Metadata, file_rows: list, dead: dict) -> tuple:
    """Rank untried official train records by new-signer value.

    *untried* means: present in the MS-ASL labels<100 train annotation list, not
    present as any local ``.npy`` or ``.mp4``, and not recorded in
    ``dead_urls.json``. That last clause matters - without it the queue would
    re-propose 177 records already known to be unavailable.
    """
    have = {r.get("msasl_record_id") for r in file_rows
            if r["split"] == "train"
            and r["source_class"] in ("official", "official_clip")}
    have.discard(None)

    extracted = defaultdict(set)      # class_directory -> signer ids on disk
    extracted_files = Counter()       # class_directory -> count on disk
    for r in file_rows:
        if r["split"] != "train" or r["source_class"] != "official" or not r["msasl_joined"]:
            continue
        extracted_files[r["class_directory"]] += 1
        if r.get("signer_id") is not None:
            extracted[r["class_directory"]].add(r["signer_id"])

    avail_signers = defaultdict(set)  # class_directory -> signers in metadata
    avail_records = Counter()
    for rec in meta.available["train"].values():
        d = rec["class_directory"]
        avail_records[d] += 1
        if rec["signer_id"] is not None:
            avail_signers[d].add(rec["signer_id"])

    videos_on_disk = defaultdict(set)  # class_directory -> video keys extracted
    for r in file_rows:
        if r["split"] == "train" and r["source_class"] == "official" and r["msasl_joined"]:
            videos_on_disk[r["class_directory"]].add(r.get("source_video_key"))

    queue, review = [], []
    seen_window = {}
    for rid in sorted(meta.available["train"]):
        rec = meta.available["train"][rid]
        if rid in have or dead.get(rid):
            continue
        d = rec["class_directory"]
        signer = rec["signer_id"]
        new_signers = avail_signers[d] - extracted[d]

        row = {
            "record_id": rid,
            "class_directory": d,
            "msasl_label": rec["msasl_label"],
            "gloss": rec["gloss"],
            "signer_id": signer,
            "signer_known": rec["signer_known"],
            "source_video_url": rec["source_video_url"],
            "source_video_key": rec["source_video_key"],
            "source_video_id": rec["source_video_id"],
            "start_time": rec["start_time"],
            "end_time": rec["end_time"],
            "duration_seconds": rec["duration_seconds"],
            "window_known": rec["window_known"],
            "signer_already_in_class": (signer in extracted[d]
                                        if signer is not None else None),
            "extracted_files_in_class": extracted_files[d],
            "extracted_signers_in_class": len(extracted[d]),
            "available_records_in_class": avail_records[d],
            "available_signers_in_class": len(avail_signers[d]),
            "new_signers_available_in_class": len(new_signers),
            "source_video_already_extracted": (rec["source_video_key"]
                                               in videos_on_disk[d]),
            "metadata_complete": bool(rec["signer_known"] and rec["url_known"]
                                      and rec["window_known"]
                                      and rec["geometry_known"]),
        }

        # Rule 4: avoid duplicate source-video windows among the queued records.
        wkey = (rec["source_video_key"], rec["start_time"], rec["end_time"])
        if rec["window_known"] and wkey in seen_window:
            row["review_reason"] = (
                f"duplicate source-video window; already queued as "
                f"{seen_window[wkey]}")
            review.append(row)
            continue
        if rec["window_known"]:
            seen_window[wkey] = rid

        # Incomplete metadata is never silently dropped.
        if not row["metadata_complete"]:
            missing = [f for f, ok in (("signer_id", rec["signer_known"]),
                                       ("source_video_url", rec["url_known"]),
                                       ("window", rec["window_known"]),
                                       ("frame_geometry", rec["geometry_known"]))
                       if not ok]
            row["review_reason"] = "incomplete metadata: missing " + ", ".join(missing)
            review.append(row)
            continue

        # Priority tiers 1-4.
        if extracted_files[d] == 0:
            tier = 0
        elif signer not in extracted[d]:
            tier = 1
        elif len(extracted[d]) < 5:
            tier = 2
        else:
            tier = 3

        row["priority_tier"] = tier
        row["priority_reason"] = PRIORITY_TIERS[tier]
        row["_sort"] = (tier, len(extracted[d]), -len(new_signers),
                        extracted_files[d], d, signer, rid)
        queue.append(row)

    queue.sort(key=lambda r: r["_sort"])

    # Signer round-robin inside each (tier, class) group. Without this, the first
    # N records of a class are all from the lowest signer id, so a small first
    # fetch batch would buy many clips from one signer and little diversity -
    # the opposite of what this queue exists to maximise. After interleaving,
    # every prefix of a group contains as many distinct signers as possible.
    by_group = defaultdict(list)
    for r in queue:
        by_group[(r["priority_tier"], r["class_directory"])].append(r)
    for group in by_group.values():
        occurrence = Counter()
        for r in group:
            occurrence[r["signer_id"]] += 1
            r["_rr"] = occurrence[r["signer_id"]]
        group.sort(key=lambda r: (r["_rr"], r["signer_id"], r["record_id"]))

    queue.sort(key=lambda r: (r["_sort"][0], r["_sort"][1], r["_sort"][2],
                               r["_sort"][3], r["class_directory"], r["_rr"],
                               r["signer_id"], r["record_id"]))
    for i, r in enumerate(queue, start=1):
        r["priority_rank"] = i
        r["signer_round_in_class"] = r.pop("_rr")
        r.pop("_sort", None)
    review.sort(key=lambda r: (r["class_directory"], r["record_id"]))
    for i, r in enumerate(review, start=1):
        r["review_rank"] = i
    return queue, review


# --------------------------------------------------------------------------- #
# Part C: summaries                                                             #
# --------------------------------------------------------------------------- #
def coverage_table(meta: Metadata, file_rows: list) -> list:
    rows = []
    for split in SPLITS:
        avail = meta.available[split]
        avail_signers = defaultdict(set)
        avail_vids = defaultdict(set)
        avail_records = Counter()
        for rec in avail.values():
            d = rec["class_directory"]
            avail_records[d] += 1
            if rec["signer_id"] is not None:
                avail_signers[d].add(rec["signer_id"])
            if rec["source_video_key"]:
                avail_vids[d].add(rec["source_video_key"])
        ext_signers = defaultdict(set)
        ext_vids = defaultdict(set)
        ext_records = Counter()
        for r in file_rows:
            if r["split"] != split or r["source_class"] != "official" or not r["msasl_joined"]:
                continue
            ext_records[r["class_directory"]] += 1
            if r.get("signer_id") is not None:
                ext_signers[r["class_directory"]].add(r["signer_id"])
            if r.get("source_video_key"):
                ext_vids[r["class_directory"]].add(r["source_video_key"])
        for d in meta.classes:
            rows.append({
                "split": split,
                "class_directory": d,
                "available_records": avail_records[d],
                "extracted_records": ext_records[d],
                "available_signers": len(avail_signers[d]),
                "extracted_signers": len(ext_signers[d]),
                "remaining_new_signers": len(avail_signers[d] - ext_signers[d]),
                "available_videos": len(avail_vids[d]),
                "extracted_videos": len(ext_vids[d]),
                "recovery_rate": (round(100 * ext_records[d] / avail_records[d], 2)
                                  if avail_records[d] else None),
            })
    rows.sort(key=lambda r: (SPLIT_RANK[r["split"]], r["class_directory"]))
    return rows


def provenance_summary(file_rows: list, meta: Metadata) -> dict:
    by = lambda pred: sum(1 for r in file_rows if pred(r))  # noqa: E731
    return {
        "total_files": len(file_rows),
        "by_kind": dict(sorted(Counter(r["kind"] for r in file_rows).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in file_rows).items())),
        "by_source_class": dict(sorted(
            Counter(r["source_class"] for r in file_rows).items())),
        "msasl_joined": by(lambda r: r["msasl_joined"]),
        "msasl_unjoined": by(lambda r: not r["msasl_joined"]),
        "signer_known": by(lambda r: r.get("signer_known") is True),
        "signer_unknown": by(lambda r: r.get("signer_known") is False),
        "prenormalized_files": by(lambda r: r.get("is_prenormalized") is True),
        "raw_landmark_files": by(lambda r: r.get("is_prenormalized") is False),
        "prenormalized_unknown": by(lambda r: r.get("is_prenormalized_known") is False),
        "visually_verified_true": by(lambda r: r.get("visually_verified") is True),
        "visually_verified_false": by(lambda r: r.get("visually_verified") is False),
        "visually_verified_unknown": by(lambda r: r.get("visually_verified") is None),
        "content_hash_known": by(lambda r: r.get("content_sha256")),
        "content_hash_withheld": by(lambda r: r.get("content_hash_known") is False),
        "recorded_dead_marker": by(lambda r: r.get("recorded_dead") is True),
        "test_files_opened": 0,
        "unjoined_paths": sorted(r["local_path"] for r in file_rows
                                 if not r["msasl_joined"])[:50],
    }


def split_provenance(file_rows: list, meta: Metadata, dead: dict) -> list:
    out = []
    for split in SPLITS:
        avail = meta.available[split]
        signers = {r["signer_id"] for r in avail.values() if r["signer_known"]}
        vids = {r["source_video_key"] for r in avail.values() if r["url_known"]}
        npy = [r for r in file_rows if r["split"] == split and r["kind"] == "npy"]
        mp4 = [r for r in file_rows if r["split"] == split and r["kind"] == "mp4"]
        # Resolve through `msasl_record_id`: the 24 NURSE recovery files carry a
        # `nurse_` filename prefix that is not part of the MS-ASL record id, and
        # counting them by filename stem understates on-disk coverage by 24.
        on_disk = {r.get("msasl_record_id") for r in npy + mp4} - {None}
        dead_in = {k for k in avail if dead.get(k)}
        ext_s = {r["signer_id"] for r in npy
                 if r["source_class"] == "official" and r.get("signer_known")}
        ext_v = {r["source_video_key"] for r in npy
                 if r["source_class"] == "official" and r.get("source_video_key")}
        out.append({
            "split": split,
            "available_records": len(avail),
            "available_signers": len(signers),
            "available_videos": len(vids),
            "npy_files": len(npy),
            "mp4_clips": len(mp4),
            "records_on_disk": len(on_disk & set(avail)),
            "records_recorded_dead": len(dead_in),
            "records_on_disk_and_also_dead": len((on_disk & set(avail)) & dead_in),
            "records_never_attempted": sum(1 for k in avail
                                           if k not in on_disk and not dead.get(k)),
            "extracted_signers": len(ext_s),
            "extracted_videos": len(ext_v),
            "recovery_rate_pct": round(100 * len(on_disk & set(avail)) / len(avail), 2)
                                 if avail else None,
            "files_opened_by_this_ledger": 0 if split in NO_OPEN_SPLITS else "all",
            "arrays_read_by_this_ledger": 0 if split in NO_OPEN_SPLITS else "shapes only",
        })
    # Cross-split leakage, on what is actually on disk.
    def keys(split, field):
        return {r[field] for r in file_rows
                if r["split"] == split and r["source_class"] == "official"
                and r["msasl_joined"] and r.get(field) is not None}
    ts, vs = keys("train", "signer_id"), keys("val", "signer_id")
    tt, vt = keys("train", "signer_id"), keys("test", "signer_id")
    tv, vv = keys("val", "signer_id"), keys("test", "signer_id")
    tvv, vvv = keys("val", "source_video_key"), keys("test", "source_video_key")
    tvt, vvt = keys("train", "source_video_key"), keys("test", "source_video_key")
    tvs, vvs = keys("train", "source_video_key"), keys("val", "source_video_key")
    return out, {
        "extracted_signer_overlap": {"train_val": len(ts & vs), "train_test": len(tt & vt),
                                     "val_test": len(tv & vv)},
        "extracted_video_overlap": {"train_val": len(tvs & vvs),
                                    "train_test": len(tvt & vvt),
                                    "val_test": len(tvv & vvv)},
    }


# --------------------------------------------------------------------------- #
# Writers                                                                       #
# --------------------------------------------------------------------------- #
def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False,
                               ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list, fields: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


FILE_LEDGER_FIELDS = [
    "local_path", "file_name", "kind", "split", "source_class", "class_directory",
    "record_id", "msasl_record_id", "msasl_label", "gloss", "org_text",
    "signer_id", "signer_known",
    "source_video_url", "source_video_id", "source_video_key", "start_time",
    "end_time", "duration_seconds", "window_known", "width", "height", "fps",
    "geometry_known", "shape", "shape_known", "storage_layout", "is_prenormalized",
    "bytes", "content_sha256", "content_hash_known", "msasl_joined",
    "provenance_source", "visually_verified", "caption_confirmed",
    "verification_basis", "label_basis", "auxiliary_corpus", "recorded_dead",
    "duplicate_of", "provenance_note",
]

QUEUE_FIELDS = [
    "priority_rank", "priority_tier", "priority_reason", "record_id",
    "class_directory", "gloss", "signer_id", "signer_already_in_class",
    "extracted_signers_in_class", "available_signers_in_class",
    "new_signers_available_in_class", "extracted_files_in_class",
    "available_records_in_class", "source_video_id", "start_time", "end_time",
    "duration_seconds", "source_video_already_extracted",
]

REVIEW_FIELDS = ["review_rank", "review_reason", "record_id", "class_directory",
                 "gloss", "signer_id", "signer_known", "source_video_id",
                 "start_time", "end_time", "metadata_complete"]

COVERAGE_FIELDS = ["split", "class_directory", "available_records",
                   "extracted_records", "recovery_rate", "available_signers",
                   "extracted_signers", "remaining_new_signers",
                   "available_videos", "extracted_videos"]


def build(data: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    classes = list(manifest["classes"])

    meta = load_metadata(classes)
    dead = load_dead()
    nurse_review = load_nurse_review()
    aux_rows, aux_signers = load_auxiliary()

    rows = build_file_ledger(meta, dead, nurse_review, aux_rows, aux_signers)
    dupes = mark_duplicates(rows)
    queue, review = build_recovery_queue(meta, rows, dead)
    coverage = coverage_table(meta, rows)
    summary = provenance_summary(rows, meta)
    split_rows, leakage = split_provenance(rows, meta, dead)

    write_json(out / "file_ledger.json", rows)
    write_json(out / "recovery_queue.json", queue)
    write_json(out / "recovery_review.json", review)
    write_json(out / "coverage_by_class.json", coverage)
    write_json(out / "provenance_summary.json",
               {"file_provenance": summary, "by_split": split_rows,
                "cross_split_overlap_on_disk": leakage})
    write_json(out / "duplicate_report.json", dupes)
    write_csv(out / "file_ledger.csv", rows, FILE_LEDGER_FIELDS)
    write_csv(out / "recovery_queue.csv", queue, QUEUE_FIELDS)
    write_csv(out / "recovery_review.csv", review, REVIEW_FIELDS)
    write_csv(out / "coverage_by_class.csv", coverage, COVERAGE_FIELDS)

    return {"file_ledger": rows, "queue": queue, "review": review,
            "coverage": coverage, "summary": summary, "splits": split_rows,
            "leakage": leakage, "duplicates": dupes, "meta": meta,
            "dead": dead}


def validate(result: dict) -> dict:
    """Assertions on counts, joins, hashes and ordering. Returns a report."""
    rows, queue, review = result["file_ledger"], result["queue"], result["review"]
    meta, coverage = result["meta"], result["coverage"]
    checks = []

    def chk(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})
        return bool(passed)

    chk("metadata_records_total", len(meta.records) == sum(
        len(v) for v in meta.available.values()),
        f"{len(meta.records)} records across three splits")

    official_npy = [r for r in rows if r["kind"] == "npy"
                    and r["source_class"] == "official"]
    by_split = Counter(r["split"] for r in official_npy)
    chk("official_npy_counts", by_split["train"] == 705 and by_split["val"] == 226
        and by_split["test"] == 365, f"train={by_split['train']} val={by_split['val']} "
        f"test={by_split['test']} (expected 705/226/365)")
    chk("auxiliary_npy_count",
        sum(1 for r in rows if r["kind"] == "npy"
            and r["source_class"] == "auxiliary") == 191, "expected 191 auxiliary")

    chk("every_official_npy_joined_to_msasl",
        all(r["msasl_joined"] for r in official_npy),
        f"{sum(1 for r in official_npy if r['msasl_joined'])}/{len(official_npy)}")

    nurse_pre = [r for r in official_npy if r["record_id"].startswith("nurse_")]
    chk("nurse_prenormalized_handled_explicitly",
        len(nurse_pre) == 24 and all(r["is_prenormalized"] is True
                                     and r["msasl_joined"] for r in nurse_pre),
        f"{len(nurse_pre)} nurse files, all prenormalized and joined")

    test_rows = [r for r in rows if r["split"] == "test"]
    chk("no_test_file_opened",
        all(r["content_hash_known"] is False and r["shape_known"] is False
            for r in test_rows) and result["summary"]["test_files_opened"] == 0,
        f"{len(test_rows)} test rows carry no content hash and no shape")

    non_test = [r for r in rows if r["split"] != "test"]
    chk("all_non_test_files_hashed",
        all(r["content_sha256"] for r in non_test),
        f"{sum(1 for r in non_test if r['content_sha256'])}/{len(non_test)} hashed")

    ranks = [r["priority_rank"] for r in queue]
    chk("queue_ranks_dense_and_sorted", ranks == list(range(1, len(queue) + 1)),
        f"ranks 1..{len(queue)}")
    keys = [(r["priority_tier"], r["extracted_signers_in_class"],
             -r["new_signers_available_in_class"], r["extracted_files_in_class"],
             r["class_directory"], r["signer_round_in_class"], r["signer_id"],
             r["record_id"]) for r in queue]
    chk("queue_total_order", keys == sorted(keys),
        "sorted by (tier, extracted signers, -new signers, extracted files, "
        "class, signer round, signer, record_id)")

    # A prefix of any (tier, class) group must contain as many distinct signers
    # as possible: this is the property that makes a small first fetch batch
    # worth running.
    groups = defaultdict(list)
    for r in queue:
        groups[(r["priority_tier"], r["class_directory"])].append(r)
    bad_prefix = []
    for key, group in sorted(groups.items()):
        avail_signers = len({r["signer_id"] for r in group})
        for n in (1, 5, 10):
            if n <= len(group):
                if len({r["signer_id"] for r in group[:n]}) != min(n, avail_signers):
                    bad_prefix.append((key, n))
    chk("queue_prefixes_maximise_signer_diversity", not bad_prefix,
        f"{len(groups)} (tier, class) groups checked at prefixes 1/5/10")

    have = {r["record_id"] for r in rows if r["split"] == "train"
            and r["source_class"] in ("official", "official_clip")}
    dead = result["dead"]
    chk("queue_excludes_on_disk_and_dead",
        not any(r["record_id"] in have or dead.get(r["record_id"]) for r in queue),
        f"{len(queue)} queued, none on disk and none recorded dead")
    chk("queue_all_train_split",
        all(r["record_id"].startswith("train_") for r in queue),
        "queue is train-only; val and test are left isolated")

    zero = {c["class_directory"] for c in coverage
            if c["split"] == "train" and c["extracted_records"] == 0}
    chk("zero_coverage_classes_are_tier0",
        all(r["priority_tier"] == 0 for r in queue
            if r["class_directory"] in zero),
        f"{len(zero)} zero-coverage classes, all their records queued at tier 0")
    chk("every_zero_coverage_class_has_queue_entries",
        all(any(r["class_directory"] == c for r in queue) for c in zero),
        f"classes: {sorted(zero)}")

    chk("review_category_held_separate",
        all(r.get("review_reason") for r in review),
        f"{len(review)} records routed to review, none dropped")
    chk("queue_and_review_are_disjoint",
        not ({r["record_id"] for r in queue} & {r["record_id"] for r in review}),
        "no record appears in both lists")

    chk("coverage_table_covers_all_classes_and_splits",
        len(coverage) == 3 * len(meta.classes),
        f"{len(coverage)} rows = 3 splits x {len(meta.classes)} classes")

    dup_paths = {d["duplicate"] for d in result["duplicates"]["exact_content_duplicates"]}
    chk("duplicate_marks_consistent",
        all(r["duplicate_of"] for r in rows if r["local_path"] in dup_paths),
        f"{len(dup_paths)} files marked as exact duplicates of a kept file")

    ov = result["leakage"]["extracted_signer_overlap"]
    chk("no_extracted_signer_leakage",
        ov["train_val"] == 0 and ov["train_test"] == 0 and ov["val_test"] == 0,
        f"signer overlap on disk: {ov}")

    # The split summary and the recovery queue must agree on what "untried"
    # means. This is the cross-check that caught the `nurse_` prefix bug: the
    # summary counted on-disk coverage by filename stem and over-reported
    # untried records by 24.
    train_row = next(s for s in result["splits"] if s["split"] == "train")
    chk("queue_length_equals_split_untried_count",
        train_row["records_never_attempted"] == len(queue)
        + len(review),
        f"split summary says {train_row['records_never_attempted']} untried; "
        f"queue {len(queue)} + review {len(review)} = {len(queue) + len(review)}")

    chk("val_and_test_are_never_queued",
        all(not r["record_id"].startswith(("val_", "test_")) for r in queue + review)
        and next(s for s in result["splits"]
                 if s["split"] == "test")["records_never_attempted"] == 0,
        "no val or test record appears in the queue; test has 0 untried records")

    return {"all_passed": all(c["pass"] for c in checks),
            "checks": checks,
            "failed_checks": [c["check"] for c in checks if not c["pass"]]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--verify-determinism", action="store_true",
                    help="build twice into temp dirs and compare hashes")
    args = ap.parse_args()

    out = args.out.resolve()
    print("EXPERIMENT 5  MS-ASL recovery ledger", flush=True)
    print(f"  metadata : {MSASL}", flush=True)
    print(f"  dataset  : {args.data}", flush=True)
    print(f"  output   : {out}", flush=True)

    result = build(args.data.resolve(), out)
    report = validate(result)
    summary = result["summary"]

    manifest = {
        "experiment": "experiment5_msasl_recovery_ledger",
        "milestone": "data-management only",
        "metadata_dir": str(MSASL),
        "dataset_dir": rel(args.data.resolve()),
        "out_dir": rel(out),
        "network_access_performed": False,
        "downloads_performed": 0,
        "models_trained": 0,
        "test_arrays_read": 0,
        "existing_artifacts_modified": False,
        "determinism": "every collection sorted by an explicit total key",
        "validation": report,
        "counts": {
            "file_ledger_rows": len(result["file_ledger"]),
            "recovery_queue": len(result["queue"]),
            "recovery_review": len(result["review"]),
            "coverage_rows": len(result["coverage"]),
            "exact_content_duplicates": len(
                result["duplicates"]["exact_content_duplicates"]),
            "same_video_window_records": len(
                result["duplicates"]["same_video_window_records"]),
        },
        "artifacts": sorted(p.name for p in out.iterdir() if p.is_file()),
    }
    write_json(out / "ledger_manifest.json", manifest)

    print(f"\n  file ledger rows        {len(result['file_ledger'])}")
    print(f"  official npy / aux npy  "
          f"{sum(1 for r in result['file_ledger'] if r['kind'] == 'npy' and r['source_class'] == 'official')}"
          f" / {sum(1 for r in result['file_ledger'] if r['kind'] == 'npy' and r['source_class'] == 'auxiliary')}")
    print(f"  mp4 clips               "
          f"{sum(1 for r in result['file_ledger'] if r['kind'] == 'mp4')}")
    print(f"  MS-ASL joined           {summary['msasl_joined']} "
          f"(unjoined {summary['msasl_unjoined']})")
    print(f"  signer known / unknown  {summary['signer_known']} / "
          f"{summary['signer_unknown']}")
    print(f"  recovery queue          {len(result['queue'])}")
    print(f"  review (not discarded)  {len(result['review'])}")
    print("\n  split            avail  onDisk  dead  untried  signers")
    for s in result["splits"]:
        print(f"  {s['split']:<10} {s['available_records']:>8}{s['records_on_disk']:>8}"
              f"{s['records_recorded_dead']:>7}{s['records_never_attempted']:>10}"
              f"{s['extracted_signers']:>10}")
    print("\n  queue tiers:")
    for t, n in sorted(Counter(r["priority_tier"] for r in result["queue"]).items()):
        print(f"    tier {t}  {n:>5}  {PRIORITY_TIERS[t]}")

    if args.verify_determinism:
        import shutil
        import tempfile
        sig = {}
        for tag in ("a", "b"):
            tmp = Path(tempfile.mkdtemp(prefix=f"ledger_{tag}_"))
            build(args.data.resolve(), tmp)
            sig[tag] = {p.name: sha256_file(p) for p in sorted(tmp.iterdir())
                        if p.is_file()}
            shutil.rmtree(tmp)
        same = sig["a"] == sig["b"]
        report["determinism"] = {
            "all_passed": same,
            "artifacts_compared": sorted(sig["a"]),
            "differing": sorted(k for k in sig["a"] if sig["a"][k] != sig["b"].get(k)),
        }
        report["all_passed"] = report["all_passed"] and same
        manifest["validation"] = report
        write_json(out / "ledger_manifest.json", manifest)
        print(f"\n  determinism            {'PASS' if same else 'FAIL'} "
              f"({len(sig['a'])} artifacts compared)")

    n_ok = sum(c["pass"] for c in report["checks"])
    print(f"\n{n_ok}/{len(report['checks'])} validation checks passed")
    if report["failed_checks"]:
        print(f"FAILED: {report['failed_checks']}")
    print(f"\nwrote artifacts to {out}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())