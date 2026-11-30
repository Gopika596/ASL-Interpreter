#!/usr/bin/env python
"""Experiment 3, step 1: audit the official and auxiliary training inventory.

Runs before any training in this experiment and answers, on the real dataset:

  1. exact official and auxiliary sample counts, overall and per class;
  2. whether the auxiliary files are genuinely *additional* data, i.e. whether
     they duplicate anything already in the training split or in the official
     val/test splits;
  3. label consistency, at two levels: the mechanical check that every selected
     file's directory gloss is the label index it is assigned, and the
     provenance-level record of how each auxiliary label was established;
  4. source distribution: which corpora the auxiliary sequences come from, how
     many distinct source videos they represent, and which classes they reach;
  5. overlap of the auxiliary set with the official validation and test
     recordings, by content hash, by nearest-neighbour distance, and by source
     video identity.

Nothing here trains, scores a model, or makes a decision about a model. The
test split is touched only to hash and to compare content, so that overlap can
be reported at all; no model is loaded and no test accuracy is computed. The
audit runs before the experiment's arms are trained, so none of its numbers can
be a post-hoc justification for a training decision.

Writes:
    ml_pipeline/models/exp_100_official_aux/data_audit.json
    ml_pipeline/models/exp_100_official_aux/per_class_inventory.csv
    ml_pipeline/models/exp_100_official_aux/auxiliary_provenance.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from app.ml.preprocessing import normalize_sequence, pad_sequence  # noqa: E402
from ml_pipeline.training.experiment1 import source_selection as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
OUT = ROOT / "ml_pipeline" / "models" / "exp_100_official_aux"
READINESS = ROOT / "ml_pipeline" / "models" / "five_classes" / "readiness_audit.json"
MSASL_MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"

# A nearest-neighbour distance below this between two independent recordings of
# different hands/people is not expected; it is reported, not thresholded into
# a decision. Chosen before the arms were trained and not used to alter either
# arm's file list.
NEAR_DUP_REPORT_THRESHOLD = 1.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def features_of(path: Path):
    """The exact training-time representation of one raw .npy, plus its length."""
    seq = np.load(path)
    return pad_sequence(normalize_sequence(seq), max_len=ss.MAX_LEN), seq.shape[0]


def motion(x):
    """Mean inter-frame landmark displacement, as the diagnosis measured it.

    Computed on the zero-padded 30-frame tensor so the figure is directly
    comparable with the recorded diagnosis number, and also on the unpadded
    frames so that padding length cannot masquerade as motion.
    """
    padded = float(np.linalg.norm(
        np.diff(x.astype(np.float64), axis=0), axis=-1).mean())
    n = int((np.abs(x).sum(axis=1) > 0).sum())
    if n > 1:
        live = x[:n]
        unpadded = float(np.linalg.norm(
            np.diff(live.astype(np.float64), axis=0), axis=-1).mean())
    else:
        unpadded = 0.0
    return padded, unpadded, n


def duplicate_report(hashes, labels_by_hash):
    """Cluster identical content hashes and describe the clusters."""
    groups = defaultdict(list)
    for rel, h in hashes.items():
        groups[h].append(rel)
    clusters = {h: sorted(v) for h, v in groups.items() if len(v) > 1}
    same_label = 0
    cross_label = []
    for members in clusters.values():
        gl = {labels_by_hash[m] for m in members}
        if len(gl) == 1:
            same_label += 1
        else:
            cross_label.append(sorted(members))
    return {
        "duplicate_files": sum(len(v) for v in clusters.values()),
        "duplicate_clusters": len(clusters),
        "largest_cluster": max((len(v) for v in clusters.values()), default=1),
        "clusters_within_one_label": same_label,
        "clusters_spanning_different_labels": len(cross_label),
        "cross_label_clusters": cross_label[:20],
        "clusters": {h: v for h, v in list(clusters.items())[:20]},
    }


def nearest_neighbour(query, query_y, reference, reference_y):
    """Min per-sequence L2 distance from each query to the reference set.

    Flat (N, 30*63) Euclidean distance, computed from the Gram identity
    `|q-r|^2 = |q|^2 + |r|^2 - 2<q,r>` so the whole comparison stays a single
    matrix product. Returns, per query, the minimum distance and whether the
    nearest reference carries the same label.
    """
    Q = query.reshape(len(query), -1).astype(np.float64)
    R = reference.reshape(len(reference), -1).astype(np.float64)
    q2 = np.einsum("ij,ij->i", Q, Q)[:, None]
    r2 = np.einsum("ij,ij->i", R, R)[None, :]
    out = np.empty(len(Q), dtype=np.float64)
    same = np.zeros(len(Q), dtype=bool)
    nn_idx = np.empty(len(Q), dtype=np.int64)
    step = max(1, int(4e7 // max(len(R), 1)))
    for i in range(0, len(Q), step):
        d = q2[i:i + step] + r2 - 2.0 * (Q[i:i + step] @ R.T)
        j = d.argmin(axis=1)
        out[i:i + step] = np.sqrt(np.maximum(d[np.arange(len(j)), j], 0.0))
        same[i:i + step] = reference_y[j] == query_y[i:i + step]
        nn_idx[i:i + step] = j
    return out, same, nn_idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    manifest = ss.read_manifest(data)
    labels = list(manifest["classes"])
    l2i = {g: i for i, g in enumerate(labels)}

    ss.reset_audit()

    # ------------------------------------------------------------------ 1 --
    # Exact inventory, resolved on disk, per source mode.
    sel_off = ss.resolve_split_files(data, "train", "official-only")
    sel_all = ss.resolve_split_files(data, "train", "official+auxiliary")
    counts = {"official": Counter(), "auxiliary": Counter()}
    paths = {"official": [], "auxiliary": []}
    for s in sel_all.samples:
        counts[s.source][s.gloss] += 1
        paths[s.source].append(s.relative_path)
    off_paths = {s.relative_path for s in sel_off.samples}
    all_paths = {s.relative_path for s in sel_all.samples}
    aux_only = all_paths - off_paths

    per_class = {}
    for g in labels:
        o, a = counts["official"][g], counts["auxiliary"][g]
        per_class[g] = {
            "official": o, "auxiliary": a, "official_only_total": o,
            "official_plus_auxiliary_total": o + a,
            "auxiliary_share_of_expanded_total": round(a / (o + a), 4)
            if (o + a) else 0.0,
            "val": manifest["per_class_counts"]["val"].get(g, 0),
            "test": manifest["per_class_counts"]["test"].get(g, 0),
            "crosses_train_floor_10": (o < 10 <= o + a),
        }

    zero_only = [g for g in labels if counts["official"][g] == 0]
    zero_both = [g for g in labels if counts["official"][g] + counts["auxiliary"][g] == 0]
    floor_off = [g for g in labels if counts["official"][g] >= 10]
    floor_all = [g for g in labels
                 if counts["official"][g] + counts["auxiliary"][g] >= 10]

    inventory = {
        "train_npy_files_on_disk": sel_all.files_found,
        "arm_a_official_only": {
            "samples": len(off_paths),
            "by_source": {"official": len(off_paths), "auxiliary": 0},
            "classes_with_at_least_one_sample": sum(
                1 for g in labels if counts["official"][g]),
            "classes_below_train_floor_10": sum(
                1 for g in labels if 0 < counts["official"][g] < 10),
            "classes_at_or_above_train_floor_10": len(floor_off),
            "labels_with_zero_train_examples": zero_only,
        },
        "arm_b_official_plus_auxiliary": {
            "samples": len(all_paths),
            "by_source": {"official": len(off_paths),
                          "auxiliary": len(aux_only)},
            "classes_with_at_least_one_sample": sum(
                1 for g in labels
                if counts["official"][g] + counts["auxiliary"][g]),
            "classes_below_train_floor_10": sum(
                1 for g in labels if 0 < counts["official"][g]
                + counts["auxiliary"][g] < 10),
            "classes_at_or_above_train_floor_10": len(floor_all),
            "labels_with_zero_train_examples": zero_both,
        },
        "additional_samples_from_auxiliary": len(aux_only),
        "additional_fraction_of_arm_a": round(len(aux_only) / len(off_paths), 4),
        "arm_a_selection_is_strict_subset_of_arm_b": off_paths < all_paths,
        "arm_b_minus_arm_a_is_exactly_the_auxiliary_set": aux_only == set(
            paths["auxiliary"]),
        "manifest_reconciliation": {
            "manifest_train_total": manifest["split_counts"]["train"],
            "manifest_auxiliary_count": manifest["auxiliary_count"],
            "on_disk_train_total": len(all_paths),
            "on_disk_auxiliary_total": len(paths["auxiliary"]),
            "totals_match_manifest": (
                manifest["split_counts"]["train"] == len(all_paths)
                and manifest["auxiliary_count"] == len(paths["auxiliary"])),
            "official_plus_auxiliary_sums_to_total": (
                len(off_paths) + len(aux_only) == len(all_paths)),
        },
        "classes_that_cross_the_10_example_floor_only_with_auxiliary": [
            g for g in labels if per_class[g]["crosses_train_floor_10"]],
        "per_class": per_class,
    }

    print("1. INVENTORY")
    print(f"   arm A official-only          : {len(off_paths):>4} samples, "
          f"{inventory['arm_a_official_only']['classes_with_at_least_one_sample']} classes, "
          f"{inventory['arm_a_official_only']['classes_at_or_above_train_floor_10']} at/above floor 10")
    print(f"   arm B official+auxiliary      : {len(all_paths):>4} samples, "
          f"{inventory['arm_b_official_plus_auxiliary']['classes_with_at_least_one_sample']} classes, "
          f"{inventory['arm_b_official_plus_auxiliary']['classes_at_or_above_train_floor_10']} at/above floor 10")
    print(f"   auxiliary additional          : {len(aux_only):>4} "
          f"({inventory['additional_fraction_of_arm_a']:.1%} of arm A)")
    print(f"   crosses floor 10 with aux only: "
          f"{inventory['classes_that_cross_the_10_example_floor_only_with_auxiliary']}")
    print(f"   totals match manifest         : "
          f"{inventory['manifest_reconciliation']['totals_match_manifest']}")

    # ------------------------------------------------------------------ 2 --
    # Content hashes over every .npy in the dataset, per split and source.
    hashes, hash_label, label_by_hash = {}, {}, {}
    feats, ys, src_of, lens = {}, {}, {}, {}
    for split, mode in (("train", "official+auxiliary"),
                        ("val", "official-only"),
                        ("test", "official-only")):
        sel = ss.resolve_split_files(data, split, mode)
        for s in sel.samples:
            p = data / s.relative_path
            key = s.relative_path
            h = sha256_file(p)
            hashes[key] = h
            hash_label[key] = s.gloss
            label_by_hash.setdefault(h, s.gloss)
            feats[key], lens[key] = features_of(p)
            ys[key] = l2i[s.gloss]
            src_of[key] = (split, s.source)
    by_split_source = Counter(src_of.values())

    # duplicates inside each source group and between official and auxiliary
    dup = {}
    for name, pred in (
            ("train_official", lambda k: src_of[k] == ("train", "official")),
            ("train_auxiliary", lambda k: src_of[k] == ("train", "auxiliary")),
            ("train_official_plus_auxiliary", lambda k: src_of[k][0] == "train"),
            ("val_official", lambda k: src_of[k] == ("val", "official")),
            ("test_official", lambda k: src_of[k] == ("test", "official"))):
        sub = {k: v for k, v in hashes.items() if pred(k)}
        dup[name] = duplicate_report(sub, hash_label)

    aux_hashes = {hashes[k] for k in paths["auxiliary"]}
    off_hashes = {hashes[k] for k in paths["official"]}
    val_hashes = {hashes[k] for k in hashes if src_of[k][0] == "val"}
    test_hashes = {hashes[k] for k in hashes if src_of[k][0] == "test"}
    # feature-space duplicates: distinct raw files can collapse to the same
    # 30x63 tensor once longer sequences are truncated.
    feat_hash = defaultdict(list)
    for k, v in feats.items():
        feat_hash[hashlib.sha256(v.tobytes()).hexdigest()].append(k)
    feat_dups = {h: v for h, v in feat_hash.items() if len(v) > 1}
    feat_aux_dups = {h: v for h, v in feat_dups.items()
                     if any(src_of[m][1] == "auxiliary" for m in v)}

    duplicates = {
        "by_group": dup,
        "exact_hash_overlap": {
            "auxiliary_and_official_train": len(aux_hashes & off_hashes),
            "auxiliary_and_official_val": len(aux_hashes & val_hashes),
            "auxiliary_and_official_test": len(aux_hashes & test_hashes),
            "official_train_and_val": len(off_hashes & val_hashes),
            "official_train_and_test": len(off_hashes & test_hashes),
            "official_val_and_test": len(val_hashes & test_hashes),
        },
        "feature_space_duplicates": {
            "note": ("after normalize_sequence + pad_sequence(30), which the "
                     "loader applies to every file; distinct raw sequences can "
                     "collapse here and a collapsed pair is one example to the "
                     "model twice"),
            "duplicate_clusters": len(feat_dups),
            "duplicate_files": sum(len(v) for v in feat_dups.values()),
            "clusters_involving_an_auxiliary_file": len(feat_aux_dups),
            "auxiliary_files_involved": len({m for v in feat_dups.values()
                                             for m in v
                                             if src_of[m][1] == "auxiliary"}),
            "clusters_spanning_different_labels": sum(
                1 for v in feat_dups.values()
                if len({hash_label[m] for m in v}) > 1),
        },
    }

    print("\n2. DUPLICATES")
    print(f"   exact hash  aux x official-train : "
          f"{duplicates['exact_hash_overlap']['auxiliary_and_official_train']}")
    print(f"   exact hash  aux x official-val   : "
          f"{duplicates['exact_hash_overlap']['auxiliary_and_official_val']}")
    print(f"   exact hash  aux x official-test  : "
          f"{duplicates['exact_hash_overlap']['auxiliary_and_official_test']}")
    print(f"   dup clusters within auxiliary    : "
          f"{dup['train_auxiliary']['duplicate_clusters']} "
          f"({dup['train_auxiliary']['duplicate_files']} files)")
    print(f"   dup clusters within official     : "
          f"{dup['train_official']['duplicate_clusters']} "
          f"({dup['train_official']['duplicate_files']} files)")
    print(f"   dup clusters across both sources : "
          f"{dup['train_official_plus_auxiliary']['duplicate_clusters']} "
          f"(spanning different labels: "
          f"{dup['train_official_plus_auxiliary']['clusters_spanning_different_labels']})")
    print(f"   feature-space dup clusters       : "
          f"{duplicates['feature_space_duplicates']['duplicate_clusters']} "
          f"({duplicates['feature_space_duplicates']['duplicate_files']} files; "
          f"{duplicates['feature_space_duplicates']['clusters_involving_an_auxiliary_file']} "
          f"involve auxiliary)")

    # ------------------------------------------------------------------ 3 --
    # Label consistency.
    readiness = json.loads(READINESS.read_text(encoding="utf-8"))
    prov_by_base = {}
    for c in readiness["classes"]:
        for p in c.get("provenance", []):
            prov_by_base[Path(p["path"]).name] = p

    aux_rows, unmapped, sha_mismatch, gloss_mismatch = [], [], [], []
    for rel in paths["auxiliary"]:
        name = Path(rel).name
        base = name[len("aux_"):] if name.startswith("aux_") else name
        p = prov_by_base.get(base)
        # the gloss encoded in the auxiliary filename must equal its directory
        parts = base.split("_")
        file_gloss = parts[0]
        entry = {"relative_path": rel, "filename_gloss": file_gloss,
                 "directory_gloss": Path(rel).parent.name,
                 "source": None, "video_id": None, "label_basis": None,
                 "sprint": None, "whole_video": None, "sha1_matches_file": None}
        if file_gloss != entry["directory_gloss"]:
            gloss_mismatch.append(rel)
        if p is None:
            unmapped.append(rel)
        else:
            entry.update({
                "source": p.get("source"), "video_id": p.get("video_id"),
                "label_basis": p.get("label_basis"),
                "sprint": p.get("sprint"), "whole_video": p.get("whole_video"),
                "sha1_matches_file": hashlib.sha1(
                    (data / rel).read_bytes()).hexdigest() == p.get("sha1"),
            })
        aux_rows.append(entry)

    # mechanical check on the loader itself, using the real loader
    Xa, ya, kept_a, sum_a = ss.load_training_arrays(
        data, "official+auxiliary", labels, manifest)
    Xo, yo, kept_o, sum_o = ss.load_training_arrays(
        data, "official-only", labels, manifest)
    loader_labels_ok = all(labels[ya[i]] == kept_a[i].gloss for i in range(len(ya)))
    loader_labels_ok_off = all(labels[yo[i]] == kept_o[i].gloss for i in range(len(yo)))
    arm_a_is_subset_of_arm_b = (
        {s.relative_path for s in kept_o} < {s.relative_path for s in kept_a})

    # label basis split, which is the honest answer on label quality
    basis = Counter(r["label_basis"] for r in aux_rows)
    per_visual = sum(v for k, v in basis.items()
                     if k and "confirm" in k)
    labels_check = {
        "loader_index_equals_directory_gloss": {
            "arm_a_official_only": loader_labels_ok_off,
            "arm_b_official_plus_auxiliary": loader_labels_ok,
            "samples_checked_arm_a": len(yo),
            "samples_checked_arm_b": len(ya),
        },
        "arm_a_file_set_is_strict_subset_of_arm_b": arm_a_is_subset_of_arm_b,
        "auxiliary_filename_gloss_matches_directory": {
            "checked": len(aux_rows), "mismatches": gloss_mismatch},
        "auxiliary_provenance_resolved": {
            "resolved": len(aux_rows) - len(unmapped),
            "unresolved": len(unmapped), "unresolved_examples": unmapped[:10],
            "sha1_content_match": sum(
                1 for r in aux_rows if r["sha1_matches_file"]),
            "sha1_mismatch": sum(
                1 for r in aux_rows if r["sha1_matches_file"] is False),
        },
        "auxiliary_label_basis": {
            "counts": dict(basis),
            "per_clip_visually_confirmed": per_visual,
            "per_clip_visually_confirmed_fraction": round(
                per_visual / len(aux_rows), 4) if aux_rows else 0.0,
            "whole_video_structural_annotation": basis.get(
                "structural-whole-video-annotation", 0),
            "limitation": ("a whole-video structural annotation says the SOURCE "
                           "VIDEO is about that gloss; it is not evidence that "
                           "this particular clip is the sign. No blinded "
                           "per-clip label review of the auxiliary set exists, "
                           "and the auxiliary provenance records no signer id, "
                           "so signer overlap with the official splits cannot "
                           "be checked for these samples"),
        },
        "official_label_basis": {
            "source": "official MS-ASL manifest, authoritative id/gloss/directory "
                      "fields",
            "note": ("the official train/val/test files carry the MS-ASL "
                     "record id in the filename; their labels come from the "
                     "corpus, not from this project's acquisition"),
        },
    }

    print("\n3. LABEL CONSISTENCY")
    print(f"   loader index == directory gloss : A={loader_labels_ok_off} "
          f"B={loader_labels_ok} ({len(ya)} samples in B)")
    print(f"   arm A subset of arm B           : {arm_a_is_subset_of_arm_b}")
    print(f"   aux provenance resolved          : "
          f"{labels_check['auxiliary_provenance_resolved']['resolved']}/{len(aux_rows)}"
          f"  sha1 content match "
          f"{labels_check['auxiliary_provenance_resolved']['sha1_content_match']}")
    print(f"   aux filename gloss == directory : "
          f"{len(gloss_mismatch)} mismatches")
    print(f"   aux label basis                  : {dict(basis)}")
    print(f"   per-clip visually confirmed      : {per_visual}/{len(aux_rows)} "
          f"({labels_check['auxiliary_label_basis']['per_clip_visually_confirmed_fraction']:.1%})")

    # ------------------------------------------------------------------ 4 --
    # Source distribution.
    by_source = Counter(r["source"] for r in aux_rows)
    by_video = Counter(r["video_id"] for r in aux_rows)
    aux_per_class = {g: counts["auxiliary"][g] for g in labels
                     if counts["auxiliary"][g]}
    src_total = sum(by_source.values())
    source_distribution = {
        "auxiliary_by_corpus": dict(by_source.most_common()),
        "auxiliary_by_corpus_fraction": {
            k: round(v / src_total, 4) for k, v in by_source.most_common()},
        "auxiliary_distinct_source_videos": len(by_video),
        "auxiliary_clips_per_source_video": {
            "mean": round(src_total / len(by_video), 3),
            "max": max(by_video.values()) if by_video else 0},
        "classes_with_at_least_one_auxiliary_sequence": len(aux_per_class),
        "classes_with_no_auxiliary_sequence": sorted(
            g for g in labels if not counts["auxiliary"][g]),
        "auxiliary_per_class_min_max_median": {
            "min": min(aux_per_class.values()) if aux_per_class else 0,
            "max": max(aux_per_class.values()) if aux_per_class else 0,
            "median": int(np.median(list(aux_per_class.values())))
            if aux_per_class else 0},
        "auxiliary_share_of_expanded_train_data": round(
            len(aux_only) / len(all_paths), 4),
        "per_class_auxiliary_counts": aux_per_class,
    }

    print("\n4. SOURCE DISTRIBUTION")
    print(f"   auxiliary corpora               : "
          f"{len(by_source)} -> {dict(by_source.most_common())}")
    print(f"   distinct source videos          : {len(by_video)} "
          f"(mean {src_total / len(by_video):.2f} clips/video, max "
          f"{max(by_video.values())})")
    print(f"   classes with aux data           : {len(aux_per_class)}/100")
    print(f"   aux share of expanded train set : "
          f"{source_distribution['auxiliary_share_of_expanded_train_data']:.1%}")

    # ------------------------------------------------------------------ 5 --
    # Overlap with official val / test recordings.
    val_keys = [k for k in hashes if src_of[k][0] == "val"]
    test_keys = [k for k in hashes if src_of[k][0] == "test"]
    aux_keys = paths["auxiliary"]

    def nn(queries, reference):
        Q = np.stack([feats[k] for k in queries])
        R = np.stack([feats[k] for k in reference])
        return nearest_neighbour(Q, np.array([ys[k] for k in queries]),
                                 R, np.array([ys[k] for k in reference]))

    def dist_summary(d, same):
        return {
            "min": round(float(d.min()), 5),
            "p01": round(float(np.percentile(d, 1)), 5),
            "p05": round(float(np.percentile(d, 5)), 5),
            "median": round(float(np.median(d)), 5),
            "mean": round(float(d.mean()), 5),
            "p95": round(float(np.percentile(d, 95)), 5),
            "max": round(float(d.max()), 5),
            "fraction_below_report_threshold": round(
                float((d < NEAR_DUP_REPORT_THRESHOLD).mean()), 4),
            "fraction_whose_nn_shares_its_label": round(float(same.mean()), 4),
        }

    def closest_pairs(qkeys, rkeys, d, same, nn_idx, k=8):
        order = np.argsort(d)[:k]
        return [{
            "distance": round(float(d[i]), 6),
            "auxiliary": qkeys[i],
            "auxiliary_label": labels[ys[qkeys[i]]],
            "nearest": rkeys[nn_idx[i]],
            "nearest_label": labels[ys[rkeys[nn_idx[i]]]],
            "same_label": bool(same[i]),
        } for i in order]

    dv, sv, iv = nn(aux_keys, val_keys)
    dt, st, it = nn(aux_keys, test_keys)
    do, so, io = nn(aux_keys, paths["official"])
    # reference group: what an official-train sequence's distance to val looks
    # like, so the auxiliary figures can be read against a baseline
    dref, sref, _ = nn(paths["official"], val_keys)

    # source-video identity: the auxiliary provenance carries WLASL video ids,
    # the official manifest carries YouTube urls
    msasl = json.loads(MSASL_MANIFEST.read_text(encoding="utf-8"))
    rec_by_id = {r["id"]: r for r in msasl["records"]}
    url_by_split = defaultdict(set)
    for r in msasl["records"]:
        url_by_split[r["split"]].add(r["url"])
    aux_videos = {r["video_id"] for r in aux_rows if r["video_id"]}
    aux_video_vs_urls = {
        s: len(aux_videos & url_by_split[s]) for s in ("train", "val", "test")}

    # how many official val/test files map to a manifest record at all
    def record_id_of(rel):
        name = Path(rel).name[:-4]
        return name[len("nurse_"):] if name.startswith("nurse_") else name

    val_ids = {record_id_of(k) for k in val_keys}
    test_ids = {record_id_of(k) for k in test_keys}
    off_ids = {record_id_of(k) for k in paths["official"]}
    mapping = {
        "official_train_files_resolving_to_a_manifest_record": len(
            off_ids & set(rec_by_id)),
        "val_files_resolving_to_a_manifest_record": len(val_ids & set(rec_by_id)),
        "test_files_resolving_to_a_manifest_record": len(
            test_ids & set(rec_by_id)),
        "official_record_id_overlap_train_val": len(off_ids & val_ids),
        "official_record_id_overlap_train_test": len(off_ids & test_ids),
        "official_record_id_overlap_val_test": len(val_ids & test_ids),
        "official_video_url_overlap_train_val": len(
            url_by_split["train"] & url_by_split["val"]),
        "official_video_url_overlap_train_test": len(
            url_by_split["train"] & url_by_split["test"]),
        "note": ("carried over from the diagnosis: the official splits are "
                 "signer-disjoint and share no record id, but 3 source videos "
                 "appear in more than one split, which weakens a strict "
                 "source-video-independence claim for the OFFICIAL data and is "
                 "independent of the auxiliary set"),
    }

    overlap = {
        "auxiliary_vs_official_val": {
            "exact_hash_overlap": len(aux_hashes & val_hashes),
            "nearest_neighbour_distance": dist_summary(dv, sv),
            "closest_pairs": closest_pairs(aux_keys, val_keys, dv, sv, iv),
        },
        "auxiliary_vs_official_test": {
            "exact_hash_overlap": len(aux_hashes & test_hashes),
            "nearest_neighbour_distance": dist_summary(dt, st),
            "closest_pairs": closest_pairs(aux_keys, test_keys, dt, st, it),
        },
        "auxiliary_vs_official_train": {
            "exact_hash_overlap": len(aux_hashes & off_hashes),
            "nearest_neighbour_distance": dist_summary(do, so),
            "closest_pairs": closest_pairs(
                aux_keys, paths["official"], do, so, io),
        },
        "reference_official_train_vs_official_val": {
            "what": ("the same statistic for official train sequences against "
                     "val, as the baseline the auxiliary rows are read "
                     "against"),
            "nearest_neighbour_distance": dist_summary(dref, sref),
        },
        "auxiliary_source_video_ids": {
            "distinct": len(aux_videos),
            "intersect_official_urls_by_split": aux_video_vs_urls,
            "note": ("the auxiliary set is WLASL and the official splits are "
                     "MS-ASL; an empty intersection means no auxiliary clip is "
                     "recorded by a video that also produced an official "
                     "sequence"),
        },
        "official_split_provenance": mapping,
        "report_threshold": NEAR_DUP_REPORT_THRESHOLD,
        "interpretation": ("these are containment statistics computed before "
                           "either arm was trained. No threshold was turned "
                           "into an exclusion: both arms run the full source "
                           "policies as specified."),
    }

    print("\n5. OVERLAP WITH OFFICIAL VAL / TEST")
    for key, title in (("auxiliary_vs_official_val", "aux x val "),
                       ("auxiliary_vs_official_test", "aux x test"),
                       ("auxiliary_vs_official_train", "aux x train"),
                       ("reference_official_train_vs_official_val",
                        "off x val ")):
        r = overlap[key]
        s = r["nearest_neighbour_distance"]
        h = r.get("exact_hash_overlap", "n/a")
        print(f"   {title} exact hash {h}"
              f"  L2 min {s['min']:.5f} p05 {s['p05']:.4f} median "
              f"{s['median']:.4f} mean {s['mean']:.4f}  "
              f"nn-same-label {s['fraction_whose_nn_shares_its_label']:.3f}")
    print(f"   aux video ids intersecting official urls "
          f"{aux_video_vs_urls}")
    print(f"   official record-id overlap train/val {mapping['official_record_id_overlap_train_val']}, "
          f"train/test {mapping['official_record_id_overlap_train_test']}, "
          f"val/test {mapping['official_record_id_overlap_val_test']}")
    print(f"   closest aux x test pair: "
          f"{overlap['auxiliary_vs_official_test']['closest_pairs'][0]}")

    # ------------------------------------------------------------------ 6 --
    # Are the two sources even the same distribution? The diagnosis reported a
    # motion ratio of 0.569; recompute it here, on this dataset, from scratch.
    mot = {"official": [], "auxiliary": []}
    lens_by = {"official": [], "auxiliary": []}
    for k, v in feats.items():
        if src_of[k][0] != "train":
            continue
        padded, unpadded, n = motion(v)
        mot[src_of[k][1]].append((padded, unpadded))
        lens_by[src_of[k][1]].append(n)
    motion_stats = {}
    for src in ("official", "auxiliary"):
        p = np.array([m[0] for m in mot[src]])
        u = np.array([m[1] for m in mot[src]])
        motion_stats[src] = {
            "samples": int(len(p)),
            "padded_motion_mean": round(float(p.mean()), 5),
            "padded_motion_median": round(float(np.median(p)), 5),
            "unpadded_motion_mean": round(float(u.mean()), 5),
            "frames_mean": round(float(np.mean(lens_by[src])), 2),
            "frames_median": int(np.median(lens_by[src])),
            "frames_over_30_truncated": int(
                (np.array(lens_by[src]) > ss.MAX_LEN).sum()),
            "frames_under_5_rejected_by_loader": int(
                (np.array(lens_by[src]) < ss.MIN_FRAMES).sum()),
            "static_sequences": int((p < 1e-6).sum()),
        }
    motion_stats["ratio_aux_over_official"] = {
        "padded": round(motion_stats["auxiliary"]["padded_motion_mean"]
                        / motion_stats["official"]["padded_motion_mean"], 5),
        "unpadded": round(motion_stats["auxiliary"]["unpadded_motion_mean"]
                          / motion_stats["official"]["unpadded_motion_mean"], 5),
    }
    motion_stats["note"] = (
        "the diagnosis recorded a 0.569 padded-motion ratio for auxiliary vs "
        "official; the unpadded figure excludes the effect of sequence length "
        "and of the 30-frame zero padding")

    print("\n6. SOURCE DISTRIBUTION SHIFT (motion)")
    for src in ("official", "auxiliary"):
        m = motion_stats[src]
        print(f"   {src:<10} padded {m['padded_motion_mean']:.5f}  "
              f"unpadded {m['unpadded_motion_mean']:.5f}  frames "
              f"median {m['frames_median']} mean {m['frames_mean']}  "
              f">30f {m['frames_over_30_truncated']}  static {m['static_sequences']}")
    print(f"   aux/official ratio padded {motion_stats['ratio_aux_over_official']['padded']}"
          f"  unpadded {motion_stats['ratio_aux_over_official']['unpadded']}")

    # ------------------------------------------------------------------ 7 --
    audit = {
        "experiment": "experiment3_official_only_vs_official_plus_auxiliary",
        "step": "1_data_audit",
        "dataset": data.relative_to(ROOT).as_posix(),
        "dataset_variant": manifest.get("variant"),
        "num_classes": len(labels),
        "split_npy_files_by_split_and_source": {
            f"{s}/{src}": n for (s, src), n in sorted(by_split_source.items())},
        "inventory": inventory,
        "duplicates": duplicates,
        "label_consistency": labels_check,
        "source_distribution": source_distribution,
        "overlap_with_official_splits": overlap,
        "motion_and_duration_by_source": motion_stats,
        "test_split_usage": {
            "test_npy_files_read_for_hash_and_distance_only": len(test_keys),
            "model_scored_on_test": False,
            "test_metric_computed": None,
            "purpose": ("report duplication and content overlap between the "
                        "auxiliary training set and the held-out recordings, "
                        "as required before training"),
            "test_used_for_any_decision": False,
            "arms_trained_after_this_audit": True,
        },
        "splits_read_by_this_process": ss.audit_log(),
        "dataset_files_written": False,
    }
    (out / "data_audit.json").write_text(json.dumps(audit, indent=2),
                                         encoding="utf-8")

    with open(out / "per_class_inventory.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gloss", "official_train", "auxiliary_train",
                    "official_only_total", "official_plus_auxiliary_total",
                    "auxiliary_share_of_expanded_total", "val", "test",
                    "crosses_train_floor_10_with_auxiliary"])
        for g in labels:
            r = per_class[g]
            w.writerow([g, r["official"], r["auxiliary"],
                        r["official_only_total"], r["official_plus_auxiliary_total"],
                        r["auxiliary_share_of_expanded_total"], r["val"],
                        r["test"], int(r["crosses_train_floor_10"])])

    with open(out / "auxiliary_provenance.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "directory_gloss", "filename_gloss",
                    "source", "video_id", "sprint", "label_basis",
                    "whole_video", "sha1_matches_file"])
        for r in sorted(aux_rows, key=lambda r: r["relative_path"]):
            w.writerow([r["relative_path"], r["directory_gloss"],
                        r["filename_gloss"], r["source"], r["video_id"],
                        r["sprint"], r["label_basis"], r["whole_video"],
                        r["sha1_matches_file"]])

    print(f"\nwrote data_audit.json, per_class_inventory.csv, "
          f"auxiliary_provenance.csv to {out}")


if __name__ == "__main__":
    main()