#!/usr/bin/env python
"""Task 3/5: apply the Day 6 review of the 24 unverified clips, then recompute
coverage and training eligibility from live disk counts.

Counts only `confirmed` sequences. `unverified` sequences are retained on disk
and reported, never counted and never deleted.

Day 5's 11 confirmed sequences are carried forward unchanged: Day 6 re-verified
them against the same video segments and nothing contradicted them.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml_pipeline.training.day5.acquisition_core import verify_sequence, sha1_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
DAY4 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
DAY5 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
DAY6 = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day6"
DAY5_RAW = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "acquisition_day5"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
D5_PROGRESS = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5" / "acquisition_progress.json"
D6_PROGRESS = OUT / "acquisition_progress.json"
D6_REVIEW = OUT / "review24_verdicts.json"
COVERAGE = OUT / "coverage_day6.json"
ELIGIBILITY = OUT / "eligibility_day6.json"
SPLITS = ("train", "val", "test")
MIN_TRAIN, MIN_VAL, MIN_TEST = 10, 1, 1


def load(p: Path, default):
    if not p.is_file():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def count_msasl() -> dict:
    out = defaultdict(lambda: {s: 0 for s in SPLITS})
    for s in SPLITS:
        d = MSASL_DIR / s
        if d.is_dir():
            for c in d.iterdir():
                if c.is_dir():
                    out[c.name][s] = sum(1 for f in c.glob("*.npy") if f.is_file())
    return {k: dict(v) for k, v in out.items()}


def seq_provenance(records: list[dict], base: Path, status=None) -> dict:
    """gloss -> confirmed sequences, verified on disk."""
    out = defaultdict(list)
    get = status or (lambda r: r.get("label_status"))
    for r in records:
        if get(r) != "confirmed":
            continue
        p = base / Path(r["sequence"]).name
        if not p.is_file():
            continue
        arr = np.load(p)
        if verify_sequence(arr):
            continue
        out[r["gloss"]].append({
            "source": r["source"], "video_id": r.get("video_id"),
            "sha1": sha1_bytes(arr.tobytes()), "bytes": int(arr.nbytes),
            "corpus": "WLASL",
        })
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- Task 3: record the Day 6 dispositions, WITHOUT touching Day 5 ---- #
    # The Day 5 progress file is a prior-sprint artifact and must stay
    # byte-identical. Day 6 dispositions are therefore written to their own
    # file and merged at read time, never stamped back into Day 5's record.
    d5 = load(D5_PROGRESS, [])
    review = load(D6_REVIEW, {})
    applied, review_log = 0, []
    for r in d5:
        key = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        v = review.get(key)
        if v is None or r.get("label_status") != "unverified":
            continue
        prev = r.get("label_status")
        applied += 1
        review_log.append({
            "key": key, "gloss": r["gloss"], "source": r["source"],
            "day5_verdict": prev, "day6_verdict": v["verdict"],
            "evidence": v["evidence"],
        })
    day5_confirmed = sum(1 for r in d5 if r.get("label_status") == "confirmed")
    review_log.sort(key=lambda x: x["key"])
    (OUT / "review24_dispositions.json").write_text(
        json.dumps({"source": D6_REVIEW.name, "applied": applied,
                    "day5_confirmed_unchanged": day5_confirmed,
                    "log": review_log}, indent=2), encoding="utf-8")

    def effective(r: dict) -> str:
        """Day 5 record with the Day 6 review applied on top, in memory only."""
        key = f"{r['gloss']}|{r['source']}|{r['video_id']}|{r['frame_start']}"
        v = review.get(key)
        return v["verdict"] if v else r.get("label_status")

    # ---- confirmed sequences, by day --------------------------------------- #
    day4 = load(PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"
                / "acquisition" / "acquisition_results.json", [])
    d4_conf = {}
    for r in day4:
        if r.get("visual_verdict") == "confirmed" and r.get("new"):
            d4_conf.setdefault(r["gloss"], []).append({
                "source": r["source"], "video_id": r["url"].rsplit("=", 1)[-1],
                "sha1": None, "corpus": "WLASL", "sprint": "day4",
            })
    d5_conf = seq_provenance(d5, DAY5, effective)
    d6 = load(D6_PROGRESS, [])
    d6_conf = seq_provenance(d6, DAY6)

    confirmed = defaultdict(list)
    for src, sprint in ((d4_conf, "day4"), (d5_conf, "day5"), (d6_conf, "day6")):
        for g, items in src.items():
            for it in items:
                confirmed[g].append({**it, "sprint": it.get("sprint", sprint)})

    unverified = defaultdict(list)
    for r in d5:
        if effective(r) == "unverified" and r.get("accepted"):
            unverified[r["gloss"]].append({"source": r["source"],
                                           "sprint": "day5"})
    for r in d6:
        if r.get("label_status") == "pending" and r.get("accepted"):
            unverified[r["gloss"]].append({"source": r["source"],
                                           "sprint": "day6",
                                           "video_id": r.get("video_id")})

    counts = count_msasl()
    classes = []
    for g in sorted(counts):
        m = counts[g]
        total = sum(m[s] for s in SPLITS)
        c = confirmed.get(g, [])
        classes.append({
            "gloss": g,
            "train": m["train"], "val": m["val"], "test": m["test"],
            "msasl_total": total,
            "verified_wlasl": len(c),
            "verified_total": total + len(c),
            "unverified_wlasl": len(unverified.get(g, [])),
            "provenance": c,
            "unverified_sources": unverified.get(g, []),
            "eligible": (m["train"] >= MIN_TRAIN and m["val"] >= MIN_VAL
                         and m["test"] >= MIN_TEST),
            "eligible_with_wlasl_train": (m["train"] + len(c) >= MIN_TRAIN
                                          and m["val"] >= MIN_VAL
                                          and m["test"] >= MIN_TEST),
        })

    elig = [c["gloss"] for c in classes if c["eligible"]]
    elig_w = [c["gloss"] for c in classes if c["eligible_with_wlasl_train"]]

    coverage = {
        "counting_rule": ("only label_status == 'confirmed' counts toward "
                          "verified_wlasl; unverified sequences are retained on "
                          "disk and reported but never counted"),
        "review24": {
            "method": ("title-card gate applied as a FLAG only (6 flags, all "
                       "false positives on dim black-background signers), then "
                       "3-frame strips across each retained hand-present run"),
            "dispositions": dict(Counter(x["day6_verdict"] for x in review_log)),
            "log": review_log,
        },
        "totals": {
            "classes": len(classes),
            "confirmed_wlasl_sequences": sum(len(v) for v in confirmed.values()),
            "confirmed_by_sprint": dict(Counter(
                it["sprint"] for v in confirmed.values() for it in v)),
            "confirmed_by_source": dict(Counter(
                it["source"] for v in confirmed.values() for it in v)),
            "classes_with_confirmed_data": len(confirmed),
            "unverified_retained": sum(len(v) for v in unverified.values()),
            "eligible_official_only": len(elig),
            "eligible_with_wlasl_as_train": len(elig_w),
        },
        "classes": classes,
    }
    COVERAGE.write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    t = coverage["totals"]
    print(f"review24 applied          : {applied} dispositions")
    print(f"  dispositions            : {coverage['review24']['dispositions']}")
    print(f"confirmed WLASL sequences : {t['confirmed_wlasl_sequences']} "
          f"({t['confirmed_by_sprint']})")
    print(f"  by source               : {t['confirmed_by_source']}")
    print(f"classes with data         : {t['classes_with_confirmed_data']}")
    print(f"unverified retained       : {t['unverified_retained']}")
    print(f"eligible official only    : {t['eligible_official_only']}")
    print(f"eligible w/ WLASL as train: {t['eligible_with_wlasl_as_train']}")
    gained = sorted({c['gloss'] for c in classes if c['verified_wlasl']})
    print(f"\nclasses with confirmed data ({len(gained)}): {gained}")
    print(f"\nwrote {COVERAGE}")


if __name__ == "__main__":
    main()
