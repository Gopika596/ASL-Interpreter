#!/usr/bin/env python
"""Day 1 Step 1: prioritised official MS-ASL training-record recovery batch.

Selects approximately 200 untried official MS-ASL **train** records for
retrieval, ordered so that the batch buys the most recognition coverage per
download.

Priority order, per the sprint brief
------------------------------------
1. Classes with zero or near-zero usable training arrays.
2. Classes with very poor current validation performance.
3. Classes with very low signer diversity.
4. Then remaining classes.

Scoring
-------
A single monotone score over three measured inputs, all read from **existing
artifacts**:

* ``train_files``      - official train arrays currently on disk
* ``distinct_signers`` - distinct signers behind those arrays
* ``validation_f1``    - per-class F1 **already recorded** in the completed
  Experiment 5 baseline run

The validation input is a prior *recorded metric*, not a re-read of validation
data: no validation array is opened by this module or by anything it selects.
Test data is never touched at all.

Selection strategy
------------------
* **Coverage first.** The six classes with zero arrays are served completely
  before any other class receives a record.
* **Signer round-robin within a class.** One record per unseen signer before any
  signer appears twice. Experiment 6A measured this is worth roughly one new
  signer per surviving clip, which is the whole point of the sprint.
* **Round-robin across classes** within each phase, so no single class can
  consume the budget and a dead-link cluster cannot starve the rest.

Only records that already exist in the recovery ledger's queue of untried
official training records are eligible. Nothing is invented, substituted or
relabelled, and no non-official source is considered.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
LEDGER = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_batch1"

TARGET_RECORDS = 200
ZERO_FILE_CLASSES_FIRST = True
MAX_PER_CLASS = 34          # guards against one class consuming the budget


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def recorded_validation_f1() -> dict:
    """Per-class validation F1 from the completed Experiment 5 baseline arm.

    A prior recorded result. Reading it opens no validation array; it is the
    only legitimate way to honour priority 2 without touching validation.
    """
    r = json.loads((ROOT / "ml_pipeline" / "models" / "exp_100_augmented" /
                    "training_results.json").read_text(encoding="utf-8"))
    acc = defaultdict(list)
    for row in r["per_arm"]["baseline"]:
        for c, v in row["per_class_val"].items():
            acc[c].append(v["f1"])
    return {c: sum(v) / len(v) for c, v in acc.items()}


def coverage() -> dict:
    """Current official-train coverage per class, from the ledger inventory."""
    led = json.loads((LEDGER / "file_ledger.json").read_text(encoding="utf-8"))
    files = Counter()
    signers = defaultdict(set)
    for r in led:
        if (r["split"] == "train" and r["source_class"] == "official"
                and r.get("msasl_joined")):
            files[r["class_directory"]] += 1
            if r.get("signer_id") is not None:
                signers[r["class_directory"]].add(r["signer_id"])
    return {"files": dict(files), "signers": {k: sorted(v) for k, v in signers.items()}}


def priority_key(cls: str, cov: dict, valf1: dict) -> tuple:
    """Lower sorts earlier = higher priority.

    Coverage first (zero files), then poor recorded validation F1, then low
    signer diversity, then the class name for determinism.
    """
    f = cov["files"].get(cls, 0)
    s = len(cov["signers"].get(cls, ()))
    v = valf1.get(cls, 0.0)
    return (f, round(v, 6), s, cls)


def signer_round_robin(cands: list, have: set) -> list:
    """One record per unseen signer before any signer repeats."""
    by = defaultdict(list)
    for c in cands:
        by[c["signer_id"]].append(c)
    for sid in by:
        by[sid].sort(key=lambda c: c["record_id"])
    picked, used = [], Counter()
    order = sorted(by, key=lambda s: by[s][0]["record_id"])
    # `while picked` would be false on entry; bound the loop by the pool size.
    while len(picked) < len(cands):
        progressed = False
        for sid in order:
            if used[sid] < len(by[sid]) and len(picked) < len(cands):
                picked.append(by[sid][used[sid]])
                used[sid] += 1
                progressed = True
        if not progressed:
            break
    for c in picked:
        c["signer_is_new_to_class"] = c["signer_id"] not in have
    return picked


def build(out: Path = OUT, target: int = TARGET_RECORDS) -> dict:
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    classes = list(manifest["classes"])
    cov = coverage()
    valf1 = recorded_validation_f1()
    queue = json.loads((LEDGER / "recovery_queue.json").read_text(encoding="utf-8"))

    # Only untried official TRAIN records are eligible.
    pool = defaultdict(list)
    for q in queue:
        if not q["record_id"].startswith("train_"):
            continue
        pool[q["class_directory"]].append(q)

    ordered = sorted(classes, key=lambda c: priority_key(c, cov, valf1))
    zero = [c for c in ordered if cov["files"].get(c, 0) == 0]
    rest = [c for c in ordered if cov["files"].get(c, 0) > 0]

    selection, per_class = [], {}
    budget = target

    def serve(classlist, limit, phase):
        nonlocal budget
        # round-robin across classes so one class cannot starve the others
        rr = {c: signer_round_robin(pool.get(c, []),
                                    set(cov["signers"].get(c, ()))) for c in classlist}
        rr = {c: v for c, v in rr.items() if v}
        cursor = {c: 0 for c in rr}
        while budget > 0 and any(cursor[c] < len(rr[c]) for c in rr):
            progressed = False
            for c in classlist:
                if budget <= 0:
                    break
                if cursor[c] < len(rr[c]) and per_class.get(c, 0) < limit:
                    rec = rr[c][cursor[c]]
                    cursor[c] += 1
                    per_class[c] = per_class.get(c, 0) + 1
                    budget -= 1
                    progressed = True
                    selection.append({**rec, "phase": phase,
                                      "class_priority_rank": ordered.index(c) + 1})
            if not progressed:
                break

    if ZERO_FILE_CLASSES_FIRST and zero:
        serve(zero, MAX_PER_CLASS, "zero_coverage")
    serve(rest, MAX_PER_CLASS, "low_coverage")

    for n, rec in enumerate(selection, 1):
        rec["batch_rank"] = n

    vids = {r["source_video_id"] for r in selection}
    new_signer_total = sum(
        1 for r in selection if r["signer_is_new_to_class"])
    plan = {
        "experiment": "day1_step1_official_msasl_recovery_batch1",
        "phase": "data recovery only - no training, no evaluation",
        "source": "official MS-ASL train records from the recovery ledger queue",
        "non_official_sources_used": [],
        "target_records": target,
        "records_selected": len(selection),
        "distinct_source_videos": len(vids),
        "records_introducing_a_new_signer": new_signer_total,
        "classes_selected": len(per_class),
        "zero_coverage_classes": zero,
        "priority_rule": ("coverage first (zero files), then lowest recorded "
                          "validation macro-F1, then lowest distinct-signer "
                          "count, then class name"),
        "validation_input": ("per-class F1 already recorded in "
                             "exp_100_augmented/training_results.json "
                             "(Experiment 5 baseline arm); no validation array "
                             "is opened"),
        "test_accessed": False,
        "per_class_plan": {
            c: {"selected": n,
                "current_files": cov["files"].get(c, 0),
                "current_signers": len(cov["signers"].get(c, ())),
                "current_signers_list": cov["signers"].get(c, []),
                "recorded_validation_f1": round(valf1.get(c, 0.0), 6),
                "untried_available": len(pool.get(c, [])),
                "new_signers_in_batch": sum(
                    1 for r in selection if r["class_directory"] == c
                    and r["signer_is_new_to_class"]),
                "projected_files_if_all_retrieved": cov["files"].get(c, 0) + n}
            for c, n in sorted(per_class.items(),
                               key=lambda kv: priority_key(kv[0], cov, valf1))},
        "candidates": selection,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "recovery_batch_plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", type=int, default=TARGET_RECORDS)
    args = ap.parse_args()
    plan = build(target=args.target)
    print("DAY 1 STEP 1  official MS-ASL training-record recovery batch")
    print(f"  selected {plan['records_selected']} records across "
          f"{plan['classes_selected']} classes, "
          f"{plan['distinct_source_videos']} distinct source videos")
    print(f"  records introducing a NEW signer: "
          f"{plan['records_introducing_a_new_signer']}")
    print(f"  zero-coverage classes served first: "
          f"{len(plan['zero_coverage_classes'])}")
    print(f"  test accessed: {plan['test_accessed']} | validation arrays "
          f"opened: 0\n")
    print(f"  {'rank':<5} {'class':<10} {'sel':>4} {'files':>6} {'signers':>8} "
          f"{'valF1':>7} {'newSgn':>7} {'projected':>10}")
    for i, (c, v) in enumerate(plan["per_class_plan"].items(), 1):
        print(f"  {i:<5} {c:<10} {v['selected']:>4} {v['current_files']:>6} "
              f"{v['current_signers']:>8} {v['recorded_validation_f1']:>7.4f} "
              f"{v['new_signers_in_batch']:>7} {v['projected_files_if_all_retrieved']:>10}")
    print(f"\n  total selected {plan['records_selected']} "
          f"(target {plan['target_records']})")
    print(f"\nwrote {rel(OUT / 'recovery_batch_plan.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())