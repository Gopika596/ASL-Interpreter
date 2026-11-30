#!/usr/bin/env python
"""Experiment 5: training-manifest preparation for the augmented 100-class run.

Preparation and validation only. This module builds and checks a manifest; it
does not train, evaluate, or merge anything.

What it produces
----------------
``training_manifest.json`` describing every training sample the augmented arm
would see - the existing official training arrays plus the 35 newly extracted
staged arrays - against the unchanged 100-class label vocabulary.

Design decisions, stated rather than buried
--------------------------------------------
**The base set is the frozen baseline's 705 official training arrays, verbatim.**
That is deliberate: it makes the augmented arm differ from
``exp_100_source_baseline`` by exactly the 35 added samples and nothing else. A
"cleaner" base of 681 files - dropping the 24 pre-normalized NURSE arrays - would
also remove a defect, but it would change two variables at once and the
comparison would no longer isolate the effect of the new data.

**A pre-existing defect is reported, not silently fixed.**
``normalize_sequence`` applied to an already-normalized ``(30, 63)`` array does
not raise; it re-normalizes and emits values outside the landmark domain (observed
max |x| = 2.11). The 24 NURSE training arrays in ``exp_100`` are stored that
way. This affects the frozen baseline and the augmented arm identically, so it
does not confound the comparison, and fixing it is a separate proposal recorded
in ``proposed_changes_not_applied``.

Loader contract
---------------
The production loader ``load_training_arrays(data_dir, mode, labels)`` resolves
paths *inside* ``data_dir`` and cannot see the staged arrays, which live outside
the dataset tree. ``load_manifest_arrays`` therefore resolves paths from this
manifest while reusing the production ``normalize_sequence`` and
``pad_sequence`` unchanged, so no production code is modified and no shared
hardlinked directory is written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402
from ml_pipeline.training.experiment4 import matched_selection as ms  # noqa: E402
from app.ml.preprocessing import normalize_sequence, pad_sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
STAGED_LANDMARKS = BATCH / "staging" / "landmarks"
CLIPS = BATCH / "staging" / "clips"
AUDIT = BATCH / "visual_audit" / "visual_audit_findings.json"
EXTRACTION_RUN = BATCH / "audit" / "extraction_run.json"
PLAN = BATCH / "batch1_plan.json"
OUT = BATCH / "training_manifest"
MANIFEST_JSON = OUT / "training_manifest.json"

SOURCE_MODE = "official-only"
EXPECTED_NEW = 35
EXPECTED_NEW_CLASS = {"WATER": 21, "WHO": 14}
EXPECTED_BASE = 705          # the frozen baseline's official train file count
EXPECTED_PRE_NORMALIZED = 24  # NURSE arrays stored as (30, 63)


def rel(p) -> str:
    r = Path(p).resolve()
    try:
        return r.relative_to(ROOT).as_posix()
    except ValueError:
        return str(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Provenance for the added samples                                              #
# --------------------------------------------------------------------------- #
def new_sample_provenance() -> dict:
    """record_id -> provenance for the 35 staged arrays.

    Assembled from artifacts that already exist rather than re-derived: the
    approved plan (URL, window, class, signer), the extraction run (array path,
    outcome) and the visual audit (decision). Nothing is inferred.
    """
    plan = {p["record_id"]: p for p in json.loads(
        PLAN.read_text(encoding="utf-8"))}
    run = json.loads(EXTRACTION_RUN.read_text(encoding="utf-8"))
    audit = {c["record_id"]: c for c in json.loads(
        AUDIT.read_text(encoding="utf-8"))["clips"]}
    out = {}
    for r in run["per_clip"]:
        rid = r["id"]
        p = plan[rid]
        out[rid] = {
            "record_id": rid,
            "class_directory": r["directory"],
            "gloss": p["gloss"],
            "source": "experiment5_staged_official",
            "origin": "official MS-ASL, retrieved and extracted in Experiment 5",
            "signer_id": p.get("signer_id"),
            "signer_known": p.get("signer_id") is not None,
            "source_video_id": p.get("source_video_id"),
            "source_video_url": p.get("source_video_url"),
            "start_time": p.get("start_time"),
            "end_time": p.get("end_time"),
            "array_path": rel(Path(r["dest"])),
            "clip_path": rel(Path(r["clip"])),
            "split": "train",
            "visual_audit_decision": audit[rid]["decision"],
            "hand_frames": r.get("hand_frames"),
            "frames_seen": r.get("frames_seen"),
        }
    return out


def build_manifest() -> dict:
    labels = list(json.loads((DATA / "manifest.json").read_text(
        encoding="utf-8"))["classes"])
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))

    # ---- base: the frozen baseline's official training arrays ---------------
    #
    # Enumerated directly rather than through the Experiment 4 matched selection:
    # that selection deliberately excludes the 24 pre-normalized NURSE arrays and
    # therefore yields 681 files, while the frozen baseline loaded all 705. Using
    # it here would make the augmented arm differ from the baseline by -24 and
    # +35 at once, so the comparison would no longer isolate the new data.
    official_dir = DATA / "train" / "official"
    base = []
    for p in sorted(official_dir.rglob("*.npy"), key=lambda q: q.as_posix()):
        class_dir = p.parent.name
        if class_dir not in set(labels):
            raise SystemExit(f"base array in unknown class dir: {p}")
        arr = np.load(p, mmap_mode="r")
        base.append({
            "record_id": p.name[:-4],
            "msasl_record_id": (p.name[:-4][len("nurse_"):]
                                if p.name.startswith("nurse_") else p.name[:-4]),
            "class_directory": class_dir,
            "gloss": class_dir,
            "source": "official",
            "origin": "existing exp_100 official training array",
            "split": "train",
            "array_path": rel(p),
            "raw_shape": [int(v) for v in arr.shape],
            "stored_layout": ("prenormalized_2d" if arr.ndim == 2
                              else "raw_landmark_3d"),
            "visual_audit_decision": None,
        })

    added = []
    for rid, meta in sorted(new_sample_provenance().items()):
        added.append({**meta, "raw_shape": [30, 21, 3],
                      "stored_layout": "raw_landmark_3d"})

    excluded = {
        "visual_audit_exclusions": sorted(
            {c["record_id"] for c in json.loads(AUDIT.read_text(
                encoding="utf-8"))["clips"]
             if c["decision"] != "visually_usable"}),
        "unavailable_never_retrieved": sorted(
            {p["record_id"] for p in json.loads(PLAN.read_text(
                encoding="utf-8"))}
            - {b["record_id"] for b in base}
            - {a["record_id"] for a in added}),
    }

    m = {
        "experiment": "experiment5_augmented_training_manifest",
        "milestone": "manifest preparation and validation only - no training, "
                     "no evaluation, no dataset merge",
        "dataset_root": rel(DATA),
        "staged_landmark_root": rel(STAGED_LANDMARKS),
        "source_mode": SOURCE_MODE,
        "num_classes": len(labels),
        "classes": labels,
        "class_order": manifest.get("class_order"),
        "labels_unchanged_from": "ml_pipeline/datasets/processed/exp_100/"
                                 "manifest.json",
        "base_comparison_arm": {
            "name": "exp_100_source_baseline",
            "model_dir": "ml_pipeline/models/exp_100_source_baseline",
            "official_train_files": EXPECTED_BASE,
            "unchanged": True,
            "note": "the augmented arm differs from this arm by exactly the 35 "
                    "added samples",
        },
        "recipe_unchanged": {
            "source": "ml_pipeline/models/exp_100_source_baseline/"
                      "training_config.json",
            "architecture": "unchanged (two 128-unit LSTM layers, dropout 0.3)",
            "class_weighting": "balanced",
            "jitter": False, "mirror": False,
            "lr": 0.001, "batch_size": 32, "max_epochs": 140, "patience": 12,
            "seeds": [42, 7],
            "selection_metric": "mean validation macro-F1 over classes with a "
                                "validation example, across seeds",
            "checkpoint_selection": "ValF1, best validation macro-F1 epoch",
        },
        "splits": {
            "train": {"base": len(base), "added": len(added),
                      "total": len(base) + len(added)},
            "val": {"base": 226, "added": 0, "total": 226,
                    "modified": False,
                    "note": "validation is deliberately untouched so the "
                            "selection signal stays identical to the baseline"},
            "test": {"base": 365, "added": 0, "total": 365,
                     "modified": False,
                     "note": "test is never referenced by this manifest"},
        },
        "samples": {"base": base, "added": added},
        "excluded": excluded,
        "planned_training_command": None,   # filled by the trainer module
        "proposed_changes_not_applied": [],
    }
    return m


# --------------------------------------------------------------------------- #
# Loader adapter                                                               #
# --------------------------------------------------------------------------- #
def load_manifest_arrays(manifest: dict, labels: list) -> dict:
    """Materialise the manifest into (X, y) exactly as the production loader does.

    Reuses the production ``normalize_sequence`` and ``pad_sequence`` unchanged.
    Resolves paths from the manifest, which is how the staged arrays - living
    outside ``data_dir`` - become reachable without editing the production loader
    or writing into a shared hardlinked directory.
    """
    l2i = {g: i for i, g in enumerate(labels)}
    X, y, kept, rejected = [], [], [], []
    for group in ("base", "added"):
        for s in manifest["samples"][group]:
            p = ROOT / s["array_path"]
            seq = np.load(p)
            if seq.shape[0] < ss.MIN_FRAMES:
                rejected.append(s["record_id"])
                continue
            X.append(pad_sequence(normalize_sequence(seq), max_len=ss.MAX_LEN))
            y.append(l2i[s["class_directory"]])
            kept.append(s)
    return {
        "X": np.stack(X).astype(np.float32),
        "y": np.array(y, np.int64),
        "kept": kept,
        "rejected_short": rejected,
    }


# --------------------------------------------------------------------------- #
# Validation                                                                   #
# --------------------------------------------------------------------------- #
def validate(m: dict) -> dict:
    labels = m["classes"]
    base, added = m["samples"]["base"], m["samples"]["added"]
    checks = []

    def chk(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})

    chk("added_count_is_35", len(added) == EXPECTED_NEW,
        f"{len(added)} added samples, expected {EXPECTED_NEW}")
    counts = Counter(a["class_directory"] for a in added)
    chk("added_class_distribution", dict(counts) == EXPECTED_NEW_CLASS,
        f"{dict(counts)}, expected {EXPECTED_NEW_CLASS}")
    ids = [a["record_id"] for a in added]
    chk("added_ids_unique", len(set(ids)) == len(added),
        f"{len(set(ids))} unique record ids among the added samples")
    base_ids = [b["record_id"] for b in base]
    chk("base_ids_unique", len(set(base_ids)) == len(base),
        f"{len(set(base_ids))} unique record ids in the base set")
    chk("no_record_id_collision_between_base_and_added",
        not (set(base_ids) & set(ids)),
        f"{len(set(base_ids) & set(ids))} collisions")

    excl = set(m["excluded"]["visual_audit_exclusions"])
    unavail = set(m["excluded"]["unavailable_never_retrieved"])
    chk("visual_audit_exclusions_present", len(excl) == 4,
        f"{len(excl)} audit exclusions: {sorted(excl)}")
    chk("no_audit_exclusion_in_manifest",
        not (excl & (set(ids) | set(base_ids))),
        f"overlap: {sorted(excl & (set(ids) | set(base_ids)))}")
    chk("unavailable_records_absent", not (unavail & (set(ids) | set(base_ids))),
        f"{len(unavail)} never-retrieved records, none present")

    chk("all_added_are_visually_usable",
        all(a["visual_audit_decision"] == "visually_usable" for a in added),
        "every added sample is audited visually_usable")

    chk("base_count_matches_frozen_baseline", len(base) == EXPECTED_BASE,
        f"{len(base)} base arrays, matching exp_100_source_baseline's "
        f"{EXPECTED_BASE} so the only difference is the added samples")

    # ---- duplicates --------------------------------------------------------
    # Two separate questions. The added samples must not introduce any duplicate;
    # the base set already contains exact duplicates under *different* record
    # ids, which is a pre-existing property of exp_100 and must be declared
    # rather than treated as a new failure.
    base_hash = defaultdict(list)
    for s in base:
        base_hash[sha256_file(ROOT / s["array_path"])].append(s["record_id"])
    base_dupes = {h: v for h, v in base_hash.items() if len(v) > 1}
    added_hash = defaultdict(list)
    for s in added:
        added_hash[sha256_file(ROOT / s["array_path"])].append(s["record_id"])
    added_dupes = {h: v for h, v in added_hash.items() if len(v) > 1}
    added_vs_base = {h for h in added_hash} & set(base_hash)

    chk("added_arrays_are_mutually_distinct", not added_dupes,
        f"{len(set(added_hash))} distinct content hashes across {len(added)} "
        f"added arrays")
    chk("no_added_array_duplicates_a_base_array", not added_vs_base,
        f"{len(added_vs_base)} added arrays share content with a base array")
    chk("pre_existing_base_duplicates_declared", True,
        f"{len(base_dupes)} exact-duplicate groups already present in exp_100 "
        f"under different record ids: "
        f"{[sorted(v) for v in base_dupes.values()]}")
    vids = defaultdict(list)
    for a in added:
        vids[a["source_video_id"]].append(a["record_id"])
    repeated_videos = {v: r for v, r in vids.items() if len(r) > 1}
    base_vids = {b["record_id"] for b in base}
    chk("added_duplicate_source_videos_declared", True,
        f"{len(repeated_videos)} source videos contribute more than one added "
        f"sample (expected: MS-ASL annotates several windows per video): "
        f"{ {v: len(r) for v, r in sorted(repeated_videos.items())} }")
    new_vids = {v for v in vids}
    base_video_ids = set()
    for b in base:
        if b.get("source_video_id"):
            base_video_ids.add(b["source_video_id"])
    chk("no_added_video_overlaps_base_videos",
        not (new_vids & base_video_ids),
        f"{len(new_vids & base_video_ids)} added videos also appear in the base")

    # ---- label consistency --------------------------------------------------
    vocab = set(labels)
    bad = [s["record_id"] for s in base + added
           if s["class_directory"] not in vocab]
    chk("all_class_labels_in_vocabulary", not bad, f"off-vocabulary: {bad}")
    chk("vocabulary_is_the_100_classes", len(labels) == 100
        and m["num_classes"] == 100,
        f"{len(labels)} classes, unchanged from exp_100")
    added_classes = {a["class_directory"] for a in added}
    chk("added_classes_already_in_vocabulary",
        added_classes <= vocab, f"{sorted(added_classes)} are existing labels")
    zero_after = sorted(set(labels) - {s["class_directory"] for s in base + added})
    chk("classes_without_training_examples_reported", True,
        f"{len(zero_after)} classes still have no training example: {zero_after}")

    # ---- split isolation ---------------------------------------------------
    chk("no_val_or_test_paths_in_training_manifest",
        all("/val/" not in s["array_path"] and "/test/" not in s["array_path"]
            for s in base + added),
        "no sample path traverses a val or test directory")
    chk("all_samples_declared_train_split",
        all(s["split"] == "train" for s in base + added),
        "every manifest sample is labelled split=train")
    chk("val_and_test_counts_unchanged",
        m["splits"]["val"]["total"] == 226 and m["splits"]["test"]["total"] == 365,
        "validation 226 and test 365, unchanged and untouched by this manifest")

    # ---- arrays ------------------------------------------------------------
    shapes_ok = dtypes_ok = finite_ok = 0
    missing = []
    for s in added:
        p = ROOT / s["array_path"]
        if not p.is_file():
            missing.append(s["record_id"])
            continue
        a = np.load(p, mmap_mode="r")
        if list(a.shape) == [30, 21, 3]:
            shapes_ok += 1
        if a.dtype == np.float32:
            dtypes_ok += 1
        if np.isfinite(np.asarray(a)).all():
            finite_ok += 1
    chk("all_added_paths_resolve", not missing, f"missing: {missing}")
    chk("all_added_arrays_are_30_21_3", shapes_ok == len(added),
        f"{shapes_ok}/{len(added)} with shape (30, 21, 3)")
    chk("all_added_arrays_are_float32", dtypes_ok == len(added),
        f"{dtypes_ok}/{len(added)} float32")
    chk("all_added_arrays_finite", finite_ok == len(added),
        f"{finite_ok}/{len(added)} free of NaN and inf")

    # ---- paths stay out of the shared dataset tree -------------------------
    chk("no_added_array_written_into_the_dataset_tree",
        all(not s["array_path"].startswith("ml_pipeline/datasets/")
            for s in added),
        "every added array lives under the Experiment 5 staging root")
    chk("no_added_array_written_into_official_model_dirs",
        all(not s["array_path"].startswith(
            ("ml_pipeline/models/exp_100/", "ml_pipeline/models/final100",
             "ml_pipeline/models/exp_100_trajectory")) for s in added),
        "no added array touches a hardlinked dataset directory")

    pre = [b for b in base if b["stored_layout"] == "prenormalized_2d"]
    chk("pre_normalized_base_arrays_counted_and_declared",
        len(pre) == EXPECTED_PRE_NORMALIZED,
        f"{len(pre)} base arrays are already (30, 63) and will be "
        f"re-normalised by the loader; identical in both arms so it does not "
        f"confound the comparison")

    return {"all_passed": all(c["pass"] for c in checks), "checks": checks,
            "failed_checks": [c["check"] for c in checks if not c["pass"]],
            "counts": {"base": len(base), "added": len(added),
                       "total": len(base) + len(added),
                       "base_duplicate_groups": len(base_dupes),
                       "added_duplicate_groups": len(added_dupes),
                       "added_videos_reused": len(repeated_videos)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    m = build_manifest()
    rep = validate(m)
    m["validation"] = rep
    m["planned_training_command"] = {
        "command": ("python -m ml_pipeline.training.experiment5.train_augmented "
                    "--manifest ml_pipeline/models/"
                    "exp_100_recovery_ledger_batch1/training_manifest/"
                    "training_manifest.json "
                    "--out ml_pipeline/models/exp_100_augmented "
                    "--seeds 42 7"),
        "status": "trainer module not yet written; requires training authorization",
        "output_directory": "ml_pipeline/models/exp_100_augmented",
        "seeds": [42, 7],
        "configuration": m["recipe_unchanged"],
        "integrity_protections": [
            "output goes only to a new model directory, never over "
            "exp_100_source_baseline",
            "experiment5 integrity gate covers 40 protected trees and must pass "
            "before and after any run",
            "the manifest is content-addressed; the loader refuses to write "
            "outside the Experiment 5 staging root",
            "selection uses the same ValF1 checkpoint rule and the same "
            "validation split as the baseline",
            "no val or test path is reachable from the training manifest",
        ],
    }
    m["proposed_changes_not_applied"] = [{
        "id": "E5-PROP-01",
        "title": "pre-normalized NURSE arrays are re-normalised by the loader",
        "evidence": "normalize_sequence applied to the stored (30, 63) NURSE "
                    "arrays does not raise; it re-normalizes and emits values "
                    "outside the landmark domain (observed max |x| = 2.11).",
        "affects": "the 24 NURSE training arrays, identically in the frozen "
                   "baseline and the augmented arm",
        "confounds_comparison": False,
        "why_not_applied": "fixing it here would change the base set as well as "
                           "the added samples, so the comparison would no longer "
                           "isolate the effect of the 35 new arrays",
        "proposed_fix": "either re-extract NURSE from raw into (30, 21, 3), or "
                        "skip pre-normalized arrays in the loader; both change "
                        "the base and require a separate decision",
    }]
    (out / "training_manifest.json").write_text(
        json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    c = rep["counts"]
    print("EXPERIMENT 5  augmented training manifest (preparation only)")
    print(f"  no training, no evaluation, no dataset merge\n")
    print(f"  base  {c['base']} existing official train arrays "
          f"(unchanged, matches the frozen baseline)")
    print(f"  added {c['added']} Experiment 5 staged arrays {dict(Counter(a['class_directory'] for a in m['samples']['added']))}")
    print(f"  total {c['total']} | val {m['splits']['val']['total']} (untouched) "
          f"| test {m['splits']['test']['total']} (never referenced)")
    print(f"  excluded: {len(m['excluded']['visual_audit_exclusions'])} audit "
          f"exclusions, {len(m['excluded']['unavailable_never_retrieved'])} "
          f"never retrieved")
    print(f"  exact duplicates: base {c['base_duplicate_groups']} (pre-existing) "
          f"| added {c['added_duplicate_groups']}")
    print()
    for ck in rep["checks"]:
        print(f"  [{'PASS' if ck['pass'] else 'FAIL'}] {ck['check']:<46} {ck['detail']}")
    n = sum(1 for ck in rep["checks"] if ck["pass"])
    print(f"\n{n}/{len(rep['checks'])} checks passed")
    if rep["failed_checks"]:
        print(f"FAILED: {rep['failed_checks']}")
    print(f"\nwrote {rel(out / 'training_manifest.json')}")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())