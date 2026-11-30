#!/usr/bin/env python
"""Task 3: per-class coverage report for all 100 classes.

For every class reports existing train/val/test, new verified acquisitions,
total usable samples, provenance and failure reasons, and whether the class
now qualifies for a defensible training experiment.

Runs the eligibility rule from Task 4 rather than a separate ad-hoc one, so the
two sections of the report cannot disagree.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from ml_pipeline.training.day5.acquisition_core import sha1_bytes, verify_sequence
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
DAY4_NPY = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "northtexas_day4"
DAY5_NPY = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "acquisition_day5"
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day5"
PRIORITY_JSON = OUT_DIR / "priority_day5.json"
PROGRESS = OUT_DIR / "acquisition_progress.json"
SUMMARY = OUT_DIR / "acquisition_summary.json"
COVERAGE = OUT_DIR / "coverage_by_class.json"
SPLITS = ("train", "val", "test")


def load(p, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default


def count_msasl() -> dict:
    out = defaultdict(lambda: {s: 0 for s in SPLITS})
    for split in SPLITS:
        d = MSASL_DIR / split
        if not d.is_dir():
            continue
        for c in d.iterdir():
            if c.is_dir():
                out[c.name][split] = sum(1 for f in c.glob("*.npy") if f.is_file())
    return {c: dict(v) for c, v in out.items()}


def accepted_records() -> list[dict]:
    """Acquisitions that passed every gate AND the visual label check."""
    recs = load(PROGRESS, [])
    out = []
    for r in recs:
        if not r.get("accepted"):
            continue
        if r.get("label_status") not in ("confirmed",):
            continue
        out.append(r)
    return out


def failure_reasons() -> dict:
    recs = load(PROGRESS, [])
    by_gloss = defaultdict(list)
    for r in recs:
        if r.get("accepted"):
            continue
        reason = str(r.get("verdict") or r.get("reason") or "unknown")
        head = reason.split(":")[0]
        by_gloss[r["gloss"]].append(head)
    return {k: sorted(set(v)) for k, v in by_gloss.items()}


def main():
    pri = load(PRIORITY_JSON, {})
    summary = load(SUMMARY, {})
    counts = count_msasl()
    accepted = accepted_records()
    failures = failure_reasons()

    acc_by_class = defaultdict(list)
    for r in accepted:
        acc_by_class[r["gloss"]].append(r)

    rows = []
    for row in pri.get("rows", []):
        g = row["gloss"]
        m = counts.get(g, {s: 0 for s in SPLITS})
        recs = acc_by_class.get(g, [])
        new_n = len(recs)
        msaasl_total = sum(m[s] for s in SPLITS)
        day4_n = row.get("acquired_northtexas_day4", 0)
        wlasl_n = row.get("acquired_wlasl_pilot", 0)
        usable = msaasl_total + wlasl_n + new_n

        # integrity of every sequence this class contributed today
        bad = []
        for r in recs:
            p = PROJECT_ROOT / r["sequence"]
            if not p.is_file():
                bad.append(f"{r['sequence']}: missing")
                continue
            reason = verify_sequence(np.load(p))
            if reason:
                bad.append(f"{p.name}: {reason}")

        rows.append({
            "gloss": g,
            "train": m["train"], "val": m["val"], "test": m["test"],
            "msasl_total": msaasl_total,
            "acquired_prior_sprints": day4_n + wlasl_n,
            "acquired_day5": new_n,
            "usable_total": usable,
            "sources": sorted({r["source"] for r in recs}),
            "new_detail": [{
                "source": r["source"], "video_id": r["video_id"],
                "frames": [r["frame_start"], r["frame_end"]],
                "run_length": r.get("quality", {}).get("run_length"),
                "motion_energy": r.get("quality", {}).get("motion_energy"),
                "detect_rate": r.get("quality", {}).get("raw_detect_rate"),
                "sequence": r["sequence"],
                "label_evidence": r.get("label_evidence", ""),
            } for r in recs],
            "candidates_total": row.get("candidates_total", 0),
            "candidates_live_source": row.get("candidates_live_source", 0),
            "live_sources_available": row.get("live_sources", []),
            "failure_reasons": failures.get(g, []),
            "priority_band": row.get("priority_band"),
            "sequence_integrity_ok": not bad,
            "integrity_problems": bad,
        })

    rows.sort(key=lambda r: (r["usable_total"], r["gloss"]))

    # Task 4 eligibility, computed here so sections 3 and 4 agree by construction
    # A class needs >= MIN_TRAIN official train samples, plus a validation
    # sample to permit checkpoint selection, plus a test sample for per-class
    # metrics. Acquired data has no official split, so it cannot satisfy these.
    for r in rows:
        reasons = []
        if r["train"] < 10:
            reasons.append(f"train={r['train']}<10")
        if r["val"] < 1:
            reasons.append("val=0 (no early-stopping signal)")
        if r["test"] < 1:
            reasons.append("test=0 (no per-class metric)")
        r["eligible_offline"] = not reasons
        r["ineligible_reasons"] = reasons
        r["would_be_eligible_with_day5_data"] = (
            r["train"] + r["acquired_day5"] >= 10 and r["val"] >= 1 and r["test"] >= 1)

    report = {
        "vocabulary_size": len(rows),
        "acquisition_summary": summary,
        "totals": {
            "classes_with_day5_gain": sum(1 for r in rows if r["acquired_day5"] > 0),
            "new_sequences": sum(r["acquired_day5"] for r in rows),
            "classes_eligible_offline": sum(1 for r in rows if r["eligible_offline"]),
            "classes_eligible_with_day5": sum(1 for r in rows
                                              if r["would_be_eligible_with_day5_data"]),
            "integrity_problems": sum(len(r["integrity_problems"]) for r in rows),
        },
        "by_source_gain": dict(Counter(
            r["gloss"] for r in rows if r["acquired_day5"] > 0)),
        "rows": rows,
    }
    COVERAGE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    t = report["totals"]
    print(f"classes audited          : {len(rows)}")
    print(f"classes that gained data : {t['classes_with_day5_gain']}")
    print(f"new verified sequences   : {t['new_sequences']}")
    print(f"eligible on official data: {t['classes_eligible_offline']}")
    print(f"eligible if day5 counted : {t['classes_eligible_with_day5']}")
    print(f"integrity problems       : {t['integrity_problems']}")
    print(f"\n{'CLASS':<13}{'TR':>4}{'VA':>4}{'TE':>4}{'NEW':>5}{'USE':>5}  {'SOURCES':<26}ELIGIBLE")
    for r in rows:
        src = ",".join(r["sources"]) or "-"
        print(f"{r['gloss']:<13}{r['train']:>4}{r['val']:>4}{r['test']:>4}"
              f"{r['acquired_day5']:>5}{r['usable_total']:>5}  {src:<26}"
              f"{'yes' if r['eligible_offline'] else 'no: ' + ';'.join(r['ineligible_reasons'])[:38]}")
    print(f"\nwrote {COVERAGE}")


if __name__ == "__main__":
    main()
