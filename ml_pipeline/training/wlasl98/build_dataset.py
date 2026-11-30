#!/usr/bin/env python
"""Build a file-backed manifest for the isolated WLASL-98 experiment.

Phase 1 only: inspect/match/verify and write manifests/split specs.
- Authoritative samples: actual on-disk .npy files in features/.
- Metadata matched from extraction_metadata.jsonl by (label, video_id==filename stem).
- Discrepancy (860 metadata-valid vs 823 on-disk/unique) recorded; no files invented/duplicated.
- Samples with missing/ambiguous signer identity excluded from signer-grouped evaluation and reported.
- 98-class label mapping is sorted present labels; LOST/THANKS recorded as unsupported (not fabricated).

No FINAL100 artifacts are read as inputs except to record the unsupported-label gap.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL100_LABELS = ROOT / "ml_pipeline" / "models" / "final100" / "word_labels.json"
FEATURES_DIR = ROOT / "ml_pipeline" / "datasets" / "external" / "wlasl_100" / "features"
METADATA_JSONL = ROOT / "ml_pipeline" / "datasets" / "external" / "wlasl_100" / "features" / "extraction_metadata.jsonl"
OUT_DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl98_experimental"
OUT_MODEL = ROOT / "ml_pipeline" / "models" / "wlasl98_experimental"
VALID_STATUSES = {"extracted", "skipped_existing_valid"}
BAD_SIGNER = {None, "", "none", "nan", "unknown", "-1"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_metadata(metadata_path: Path):
    records = []
    with metadata_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["_line"] = i
            records.append(obj)
    return records


def main():
    ap = argparse.ArgumentParser(description="Build WLASL-98 file-backed manifest")
    ap.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    ap.add_argument("--metadata", type=Path, default=METADATA_JSONL)
    ap.add_argument("--out-data", type=Path, default=OUT_DATA)
    ap.add_argument("--out-model", type=Path, default=OUT_MODEL)
    ap.add_argument("--final100-labels", type=Path, default=FINAL100_LABELS)
    args = ap.parse_args()

    args.out_data.mkdir(parents=True, exist_ok=True)
    args.out_model.mkdir(parents=True, exist_ok=True)

    all_meta = load_metadata(args.metadata)
    valid_meta = [m for m in all_meta if m.get("status") in VALID_STATUSES]

    by_lv = defaultdict(list)
    for m in valid_meta:
        by_lv[(m.get("label"), str(m.get("video_id")))].append(m)

    disk_paths = sorted(Path(p) for p in glob.glob(str(args.features_dir / "*" / "*.npy")))
    disk_keys = [(p.parent.name, p.stem) for p in disk_paths]

    target_labels = json.loads(args.final100_labels.read_text(encoding="utf-8"))
    present_labels = sorted({k[0] for k in by_lv if k[0] is not None})
    unsupported = sorted(set(target_labels) - set(present_labels))
    extra_not_in_target = sorted(set(present_labels) - set(target_labels))

    dup_groups = {k: v for k, v in by_lv.items() if len(v) > 1}
    dup_extra_records = sum(len(v) - 1 for v in dup_groups.values())
    dup_detail = []
    for k, v in sorted(dup_groups.items()):
        statuses = [x.get("status") for x in v]
        signers = [str(x.get("signer_id")) for x in v]
        dup_detail.append({
            "label": k[0], "video_id": k[1], "records": len(v),
            "statuses": statuses, "signer_ids": signers,
            "all_same_signer": len(set(signers)) == 1,
            "meta_lines": [x.get("_line") for x in v],
        })

    matched, unmatched_disk, excluded_missing_signer, excluded_ambiguous = [], [], [], []
    for p, key in zip(disk_paths, disk_keys):
        ms = by_lv.get(key, [])
        rel = p.relative_to(ROOT).as_posix()
        if len(ms) == 0:
            unmatched_disk.append({"path": rel, "label": key[0], "video_id": key[1]})
            continue
        ms_sorted = sorted(ms, key=lambda x: x.get("_line", 0))
        m = ms_sorted[0]
        sid = m.get("signer_id")
        sid_bad = sid is None or str(sid).strip().lower() in BAD_SIGNER
        sample = {
            "path": rel,
            "label": key[0],
            "video_id": key[1],
            "filename": p.name,
            "signer_id": None if sid_bad else str(sid),
            "status_in_metadata": m.get("status"),
            "metadata_records_for_key": len(ms),
            "meta_lines": [x.get("_line") for x in ms_sorted],
            "gloss": m.get("gloss"),
            "split_original": m.get("split_original"),
            "source": m.get("source"),
            "url": m.get("url"),
            "variation_id": m.get("variation_id"),
            "instance_id": m.get("instance_id"),
            "bbox": m.get("bbox"),
            "fps": m.get("fps"),
            "sha256": sha256_file(p),
        }
        if sid_bad:
            excluded_missing_signer.append({**sample, "reason": "missing_or_ambiguous_signer_id"})
        else:
            matched.append(sample)

    disk_key_set = set(disk_keys)
    meta_valid_not_on_disk = []
    for k, v in sorted(by_lv.items()):
        if k not in disk_key_set:
            meta_valid_not_on_disk.append({
                "label": k[0], "video_id": k[1], "records": len(v),
                "statuses": [x.get("status") for x in v],
                "meta_lines": [x.get("_line") for x in v],
            })

    usable = list(matched)
    labels_sorted = sorted({s["label"] for s in usable})
    label_to_index = {l: i for i, l in enumerate(labels_sorted)}

    by_class = defaultdict(list)
    by_signer = defaultdict(list)
    for s in usable:
        by_class[s["label"]].append(s)
        by_signer[s["signer_id"]].append(s)
    signer_classes = {sid: sorted({x["label"] for x in items}) for sid, items in by_signer.items()}

    class_stats = []
    for label in labels_sorted:
        items = by_class[label]
        signers = sorted({x["signer_id"] for x in items})
        vids = sorted({x["video_id"] for x in items})
        class_stats.append({
            "label": label, "index": label_to_index[label],
            "samples": len(items), "unique_signers": len(signers), "unique_videos": len(vids),
            "signers": signers,
        })

    discrepancy = {
        "metadata_total_records": len(all_meta),
        "metadata_valid_records_extracted_or_skipped": len(valid_meta),
        "metadata_valid_unique_label_video_keys": len(by_lv),
        "on_disk_npy_files": len(disk_paths),
        "on_disk_files_matched_to_metadata": len(matched) + len(excluded_missing_signer),
        "on_disk_files_unmatched_to_metadata": len(unmatched_disk),
        "metadata_valid_keys_not_on_disk": meta_valid_not_on_disk,
        "duplicate_label_video_groups": len(dup_groups),
        "duplicate_extra_records_accounting_gap": dup_extra_records,
        "explanation": (
            "Each on-disk .npy is keyed by (class folder, filename stem)==(label,video_id) "
            "and matches exactly one unique (label,video_id) identity present in metadata. "
            "37 (label,video_id) identities have two metadata records each (extracted + "
            "skipped_existing_valid) but only one physical file per identity; this accounts "
            "for 860 metadata-valid records versus 823 unique on-disk samples. No files were "
            "invented or duplicated."
        ),
        "duplicate_group_status_pairs": {str(k): v for k, v in Counter(
            tuple(sorted(str(x.get("status")) for x in grp)) for grp in dup_groups.values()
        ).items()} if dup_groups else {},
        "duplicate_groups_all_same_signer": sum(1 for d in dup_detail if d["all_same_signer"]),
        "duplicate_groups_different_signer": sum(1 for d in dup_detail if not d["all_same_signer"]),
        "duplicate_detail": dup_detail,

    }

    label_mapping = {
        "experiment": "wlasl98_experimental",
        "num_classes": len(labels_sorted),
        "labels": labels_sorted,
        "label_to_index": label_to_index,
        "unsupported_target_labels": unsupported,
        "unsupported_note": (
            "LOST and THANKS are absent from extracted WLASL-100 features and are explicitly "
            "unsupported (not fabricated, not mapped). This experiment is a 98-class subset "
            "and is NOT a valid 100-class/FINAL100 model."
        ),
        "extra_labels_not_in_final100_target": extra_not_in_target,
        "label_order": "alphabetical over present, signer-eligible extracted classes",
    }

    samples_out = []
    for s in usable:
        samples_out.append({
            "path": s["path"], "label": s["label"], "label_index": label_to_index[s["label"]],
            "video_id": s["video_id"], "signer_id": s["signer_id"], "filename": s["filename"],
            "status_in_metadata": s["status_in_metadata"],
            "metadata_records_for_key": s["metadata_records_for_key"],
            "meta_lines": s["meta_lines"], "gloss": s["gloss"],
            "split_original": s["split_original"], "source": s["source"], "sha256": s["sha256"],
        })

    manifest = {
        "experiment": "wlasl98_experimental",
        "phase": "data_preparation_only",
        "no_training_run": True,
        "source_features_dir": args.features_dir.relative_to(ROOT).as_posix(),
        "source_metadata": args.metadata.relative_to(ROOT).as_posix(),
        "verified_on_disk_npy_files": len(disk_paths),
        "matched_on_disk_files": len(matched) + len(excluded_missing_signer),
        "unmatched_on_disk_files": unmatched_disk,
        "usable_for_signer_grouped_eval": len(usable),
        "excluded_from_signer_grouped_eval": {
            "missing_or_ambiguous_signer": len(excluded_missing_signer),
            "ambiguous_metadata_identity": len(excluded_ambiguous),
            "unmatched_disk_file": len(unmatched_disk),
            "details_missing_or_ambiguous_signer": excluded_missing_signer,
            "details_ambiguous_metadata_identity": excluded_ambiguous,
        },
        "label_mapping_file": (args.out_model / "word_labels.json").relative_to(ROOT).as_posix(),
        "num_classes": len(labels_sorted),
        "labels": labels_sorted,
        "unsupported_target_labels": unsupported,
        "samples_file": (args.out_data / "samples_verified.jsonl").relative_to(ROOT).as_posix(),
        "discrepancy_report_file": (args.out_data / "discrepancy_report.json").relative_to(ROOT).as_posix(),
        "class_stats_file": (args.out_data / "class_stats.json").relative_to(ROOT).as_posix(),
        "signer_stats_file": (args.out_data / "signer_stats.json").relative_to(ROOT).as_posix(),
        "notes": [
            "File-backed manifest: every usable sample corresponds to an actual on-disk .npy.",
            "No MS-ASL combined. No random sample-level split. No FINAL100 artifacts modified.",
            "98-class experimental subset only; LOST/THANKS unsupported, not fabricated.",
        ],
    }

    signer_stats = {
        "unique_signers_usable": len(by_signer),
        "signers_in_multiple_classes": sum(1 for c in signer_classes.values() if len(c) > 1),
        "signers_single_class_only": sum(1 for c in signer_classes.values() if len(c) == 1),
        "per_signer": [
            {"signer_id": sid, "samples": len(items), "num_classes": len(signer_classes[sid]),
             "classes": signer_classes[sid]}
            for sid, items in sorted(by_signer.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ],
    }

    (args.out_data / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_data / "discrepancy_report.json").write_text(json.dumps(discrepancy, indent=2), encoding="utf-8")
    (args.out_data / "class_stats.json").write_text(json.dumps(class_stats, indent=2), encoding="utf-8")
    (args.out_data / "signer_stats.json").write_text(json.dumps(signer_stats, indent=2), encoding="utf-8")
    (args.out_model / "word_labels.json").write_text(json.dumps(labels_sorted, indent=2), encoding="utf-8")
    (args.out_data / "label_mapping.json").write_text(json.dumps(label_mapping, indent=2), encoding="utf-8")
    with (args.out_data / "samples_verified.jsonl").open("w", encoding="utf-8") as f:
        for s in samples_out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"on-disk npy files      : {len(disk_paths)}")
    print(f"matched to metadata    : {len(matched)+len(excluded_missing_signer)}")
    print(f"unmatched disk files   : {len(unmatched_disk)}")
    print(f"usable (signer known)  : {len(usable)}")
    print(f"excluded missing signer: {len(excluded_missing_signer)}")
    print(f"excluded ambiguous id  : {len(excluded_ambiguous)}")
    print(f"classes                : {len(labels_sorted)}")
    print(f"unsupported            : {unsupported}")
    print(f"metadata-valid records : {len(valid_meta)}  unique(label,video): {len(by_lv)}")
    print(f"duplicate groups       : {len(dup_groups)}  extra records: {dup_extra_records}")
    print(f"meta-valid not on disk : {len(meta_valid_not_on_disk)}")
    print(f"wrote {args.out_data / 'manifest.json'}")


if __name__ == "__main__":
    main()
