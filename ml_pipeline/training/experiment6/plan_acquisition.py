#!/usr/bin/env python
"""Experiment 6: build the signer-diversity acquisition plan.

Selects, for each target class, the untried official MS-ASL training records
whose signer is **not yet represented** in that class's extracted training data.

Selection rule
--------------
Two filters, in this order:

1. **Thin class.** Distinct extracted signers between 1 and 2 inclusive.
2. **Measurable.** The class has at least one validation example and at least one
   test example, so an improvement could in principle be observed. Class-level
   support counts come from the existing manifest; **no sample is loaded**.

The 30 classes meeting both criteria are ranked by combined validation + test
support, and the top ``TARGET_COUNT`` are taken. On this data that yields a clean
cut: the six selected score 9 or more, the seventh scores 8.

Candidate ranking
-----------------
Within a class, candidates are ordered signer round-robin - one record per unseen
signer before any signer appears twice - then by record id. This maximises the
number of *distinct new signers per download*, which is the entire point: with a
measured 57.6% historical link-rot failure rate, every extra candidate spent on a
signer we already have is wasted.

No record is invented, substituted or relabelled. Every candidate is an existing
entry in the recovery ledger's queue of untried official training records.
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
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_signer_acquisition"

TARGET_COUNT = 6
CANDIDATES_PER_CLASS = 8
MAX_THIN_SIGNERS = 2
MIN_THIN_SIGNERS = 1


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def load_context() -> dict:
    """Class-level context. Manifest counts only - no array is opened."""
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    ledger = json.loads((LEDGER / "file_ledger.json").read_text(
        encoding="utf-8"))
    train = [r for r in ledger
             if r["split"] == "train" and r["source_class"] == "official"
             and r.get("msasl_joined")]
    signers = defaultdict(set)
    files = Counter()
    for r in train:
        files[r["class_directory"]] += 1
        if r.get("signer_id") is not None:
            signers[r["class_directory"]].add(r["signer_id"])
    return {
        "classes": list(manifest["classes"]),
        "val_counts": manifest["per_class_counts"]["val"],
        "test_counts": manifest["per_class_counts"]["test"],
        "signers": {k: sorted(v) for k, v in signers.items()},
        "train_files": dict(files),
        "train_record_ids": {r["record_id"] for r in train},
    }


def select_targets(ctx: dict) -> tuple:
    thin = []
    for g in ctx["classes"]:
        s = len(ctx["signers"].get(g, ()))
        v = ctx["val_counts"].get(g, 0)
        t = ctx["test_counts"].get(g, 0)
        if MIN_THIN_SIGNERS <= s <= MAX_THIN_SIGNERS and v >= 1 and t >= 1:
            thin.append({"class": g, "distinct_signers": s, "val_support": v,
                         "test_support": t, "measurable_mass": v + t,
                         "train_files": ctx["train_files"].get(g, 0)})
    thin.sort(key=lambda x: (-x["measurable_mass"], x["class"]))
    for rank, t in enumerate(thin, 1):
        t["thin_rank"] = rank
    return thin[:TARGET_COUNT], thin


def candidates_for(cls: str, ctx: dict, queue: list,
                   limit: int = CANDIDATES_PER_CLASS) -> list:
    have = set(ctx["signers"].get(cls, ()))
    pool = [q for q in queue
            if q["class_directory"] == cls
            and q["record_id"] not in ctx["train_record_ids"]
            and q.get("signer_id") is not None
            and q["signer_id"] not in have]
    # signer round-robin: one record per unseen signer before repeating
    by_signer = defaultdict(list)
    for q in pool:
        by_signer[q["signer_id"]].append(q)
    for sid in by_signer:
        by_signer[sid].sort(key=lambda q: q["record_id"])
    picked, used = [], Counter()
    order = sorted(by_signer, key=lambda s: (by_signer[s][0]["record_id"], s))
    while len(picked) < limit:
        progressed = False
        for sid in order:
            if used[sid] < len(by_signer[sid]) and len(picked) < limit:
                picked.append(by_signer[sid][used[sid]])
                used[sid] += 1
                progressed = True
        if not progressed:
            break
    out = []
    for rank, q in enumerate(picked, 1):
        rec = dict(q)
        rec["class_rank"] = rank
        rec["signer_is_new_to_class"] = rec["signer_id"] not in have
        rec["signers_already_in_class"] = sorted(have)
        rec["new_signers_after_this"] = sorted(have | {rec["signer_id"]})
        out.append(rec)
    return out


def build(out: Path = OUT) -> dict:
    ctx = load_context()
    queue = json.loads((LEDGER / "recovery_queue.json").read_text(
        encoding="utf-8"))
    targets, thin_all = select_targets(ctx)

    planned = []
    for t in targets:
        cls = t["class"]
        cands = candidates_for(cls, ctx, queue)
        projected = set(ctx["signers"].get(cls, ())) | {c["signer_id"]
                                                        for c in cands}
        planned.append({
            **t,
            "current_signers": ctx["signers"].get(cls, []),
            "current_train_files": ctx["train_files"].get(cls, 0),
            "candidates_planned": len(cands),
            "distinct_new_signers_available": len(
                {c["signer_id"] for c in cands}),
            "projected_signers_if_all_retrieved": len(projected),
            "projected_signer_gain": len(projected) - len(ctx["signers"].get(cls, [])),
            "candidates": cands,
        })

    plan = {
        "experiment": "experiment6a_signer_diversity_acquisition",
        "phase": "acquisition and staging only - no training, no evaluation",
        "dataset_read": rel(DATA),
        "ledger_read": rel(LEDGER),
        "output_dir": rel(out),
        "vocabulary_size": len(ctx["classes"]),
        "vocabulary_unchanged": True,
        "source_policy": "official MS-ASL only",
        "target_selection_rule": {
            "thin": f"{MIN_THIN_SIGNERS}..{MAX_THIN_SIGNERS} distinct extracted "
                    f"training signers",
            "measurable": "at least one validation example and at least one test "
                          "example (class-level counts from the manifest only; no "
                          "sample loaded)",
            "ranked_by": "combined validation + test support, descending",
            "classes_matching": len(thin_all),
            "selected": TARGET_COUNT,
            "cut_is_clean": (thin_all[TARGET_COUNT - 1]["measurable_mass"]
                             > thin_all[TARGET_COUNT]["measurable_mass"]),
            "cut_margin": (thin_all[TARGET_COUNT - 1]["measurable_mass"]
                           - thin_all[TARGET_COUNT]["measurable_mass"]),
        },
        "candidates_per_class": CANDIDATES_PER_CLASS,
        "ranking": "signer round-robin, then record id - maximises distinct new "
                   "signers per download given measured link rot",
        "target_classes": [t["class"] for t in targets],
        "targets": planned,
        "all_thin_measurable_classes": thin_all,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "acquisition_plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return plan


def main() -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    plan = build()
    tsr = plan["target_selection_rule"]
    print("EXPERIMENT 6A  signer-diversity acquisition plan")
    print(f"  {tsr['classes_matching']} thin measurable classes -> "
          f"selected {tsr['selected']} (clean cut: {tsr['cut_is_clean']}, "
          f"margin {tsr['cut_margin']} support)")
    print(f"\n  {'class':<9} {'signers':>8} {'files':>6} {'val':>4} {'test':>5} "
          f"{'cand':>5} {'newSgn':>7} {'projSgn':>8}")
    total = 0
    for t in plan["targets"]:
        total += t["candidates_planned"]
        print(f"  {t['class']:<9} {t['distinct_signers']:>8} "
              f"{t['current_train_files']:>6} {t['val_support']:>4} "
              f"{t['test_support']:>5} {t['candidates_planned']:>5} "
              f"{t['distinct_new_signers_available']:>7} "
              f"{t['projected_signers_if_all_retrieved']:>8}")
    vids = {c["source_video_id"] for t in plan["targets"] for c in t["candidates"]}
    print(f"\n  total candidates {total} | distinct source videos {len(vids)}")
    print(f"\nwrote {rel(OUT / 'acquisition_plan.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())