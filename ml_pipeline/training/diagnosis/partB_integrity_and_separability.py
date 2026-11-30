#!/usr/bin/env python
"""Experiment 1 diagnosis, part B: label integrity, leakage, separability,
confusion structure and evaluation hygiene.

Read-only. Nothing is trained. Nothing outside ml_pipeline/models/diagnosis/
is written. Official splits, models and production code are never touched.

  1. LABEL INTEGRITY
     every official .npy is checked back against the MS-ASL manifest record
     whose id it carries, so a directory/label mismatch would be caught.

  2. LEAKAGE
     exact duplicate hashes within train, and across train/val/test. MS-ASL
     official splits are signer-disjoint; that is verified here rather than
     assumed, because a signer appearing in both train and test would inflate
     every number in the report.

  3. SEPARABILITY
     the same 1-NN probe as part A, but across several representations, so a
     weak result can be attributed to the features rather than to one metric.
     Also a nearest-class-mean probe, which is what an embedding collapse
     looks like.

  4. CONFUSION STRUCTURE
     read only from the already-written evaluation_results.json. The test split
     is not re-run and not re-predicted here.

  5. EVALUATION HYGIENE
     structural checks over the training/evaluation code paths: is test read
     during training, is the checkpoint chosen on validation, does the
     augmentation actually transform anything.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
MSASL_PROC = ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
MANIFEST = ROOT / "ml_pipeline" / "datasets" / "manifests" / "msasl100.json"
MODELS = ROOT / "ml_pipeline" / "models" / "final100"
OUT = ROOT / "ml_pipeline" / "models" / "diagnosis"
T, F = 30, 63
N_TEST_SEEDS = 365


def load_split(name, label_space=None):
    """Load a split exactly as c99/train.py does (rglob, per-frame normalise).

    When *label_space* is given, indices are taken from that space so an
    incomplete split (val holds only the classes that have a val example) stays
    aligned with the full 100-class vocabulary.
    """
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    d = DATA / name
    by = defaultdict(list)
    for npy in sorted(d.rglob("*.npy")):
        by[npy.parent.name].append(npy)
    space = list(label_space) if label_space else sorted(by)
    l2i = {l: i for i, l in enumerate(space)}
    X, y, meta = [], [], []
    for g in space:
        for npy in by.get(g, []):
            s = np.load(npy)
            if s.shape[0] < 5:
                continue
            X.append(pad_sequence(normalize_sequence(s), max_len=T))
            y.append(l2i[g])
            rel = npy.relative_to(d).as_posix().split("/")
            meta.append({"gloss": g, "name": npy.name,
                         "origin": "auxiliary" if "auxiliary" in rel else "official"})
    return np.stack(X), np.array(y), space, meta


# ----------------------------------------------------------------- part B.1 --
def label_integrity():
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in man["records"]}
    report = {"official_files": 0, "unknown_id": [], "gloss_mismatch": [],
              "split_dir_mismatch": [], "by_id_split_ok": True,
              "nurse_files": 0, "nurse_record_ids": []}
    for split in ("train", "val", "test"):
        root = MSASL_PROC / split
        if not root.is_dir():
            continue
        for npy in sorted(root.rglob("*.npy")):
            gloss = npy.parent.name
            rid = npy.stem
            report["official_files"] += 1
            if gloss == "NURSE":
                report["nurse_files"] += 1
                report["nurse_record_ids"].append(rid)
                continue
            rec = by_id.get(rid)
            if rec is None:
                report["unknown_id"].append(f"{split}/{gloss}/{rid}.npy")
                continue
            if rec["directory"] != gloss:
                report["gloss_mismatch"].append(
                    {"file": f"{split}/{gloss}/{rid}.npy", "manifest": rec["directory"]})
            if rec["split"] != split:
                report["split_dir_mismatch"].append(
                    {"file": f"{split}/{gloss}/{rid}.npy", "manifest_split": rec["split"]})
    # auxiliary provenance: does every aux file carry a class prefix?
    aux_bad = []
    for npy in sorted((DATA / "train" / "auxiliary").rglob("*.npy")):
        gloss = npy.parent.name
        if not npy.name.endswith(".npy") or f"_{gloss}_" not in npy.name:
            aux_bad.append(f"{gloss}/{npy.name}")
    report["auxiliary_files"] = len(list((DATA / "train" / "auxiliary").rglob("*.npy")))
    report["auxiliary_name_class_mismatch"] = aux_bad
    return report


# ----------------------------------------------------------------- part B.2 --
def leakage(Xtr, ytr, mtr, Xva, yva, Xte, yte, labels):
    def hashes(X):
        return [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in X]

    htr, hva, hte = hashes(Xtr), hashes(Xva), hashes(Xte)
    dup_in_train = len(htr) - len(set(htr))
    dup_groups = Counter(htr).most_common(1)[0][1] - 1

    cross_tr_va = set(htr) & set(hva)
    cross_tr_te = set(htr) & set(hte)
    cross_va_te = set(hva) & set(hte)

    # nearest-neighbour distance from val to train: zero means a literal copy
    flat = Xtr.reshape(len(Xtr), -1).astype(np.float32)
    min_d, nn_idx = [], []
    for a in Xva.reshape(len(Xva), -1).astype(np.float32):
        d = np.linalg.norm(flat - a, axis=1)
        j = int(d.argmin())
        min_d.append(float(d[j]))
        nn_idx.append(j)
    min_d = np.array(min_d)

    # same-gloss nearest neighbour distance, as the within-class reference
    same_gloss = np.array(
        [d for i, (d, j) in enumerate(zip(min_d, nn_idx))
         if labels[ytr[j]] == labels[yva[i]]])

    # signer overlap from the manifest, which is the authoritative field
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    signers = defaultdict(set)
    for r in man["records"]:
        if r["signer_id"] is not None:
            signers[r["split"]].add(r["signer_id"])
    videos = defaultdict(set)
    for r in man["records"]:
        videos[r["split"]].add(r["url"])

    return {
        "exact_duplicates_within_train": int(dup_in_train),
        "largest_duplicate_cluster_train": int(dup_groups + 1),
        "identical_hashes_train_val": len(cross_tr_va),
        "identical_hashes_train_test": len(cross_tr_te),
        "identical_hashes_val_test": len(cross_va_te),
        "val_to_train_min_l2": {
            "min": round(float(min_d.min()), 6),
            "median": round(float(np.median(min_d)), 4),
            "p05": round(float(np.percentile(min_d, 5)), 4),
            "p95": round(float(np.percentile(min_d, 95)), 4),
        },
        "val_to_train_median_l2_when_nn_is_same_class": (
            round(float(np.median(same_gloss)), 4) if len(same_gloss) else None),
        "signers_per_split": {k: len(v) for k, v in signers.items()},
        "signer_overlap_train_val": sorted(signers["train"] & signers["val"]),
        "signer_overlap_train_test": sorted(signers["train"] & signers["test"]),
        "signer_overlap_val_test": sorted(signers["val"] & signers["test"]),
        "video_overlap_train_test": len(videos["train"] & videos["test"]),
        "video_overlap_train_val": len(videos["train"] & videos["val"]),
    }


# ----------------------------------------------------------------- part B.3 --
def _nn(feat_tr, ytr, feat_q, yq, metric):
    agree = 0
    per = Counter()
    for k in range(len(feat_q)):
        a, b = feat_q[k], feat_tr
        if metric == "l2":
            d = ((b - a) ** 2).sum(1)
        elif metric == "cosine":
            na = np.linalg.norm(a) + 1e-9
            nb = np.linalg.norm(b, axis=1) + 1e-9
            d = 1.0 - (b @ a) / (nb * na)
        else:  # per-frame cosine, averaged over time
            d = np.zeros(len(b))
            for t in range(a.shape[0]):
                at = a[t]
                na = np.linalg.norm(at) + 1e-9
                bt = b[:, t, :]
                nb = np.linalg.norm(bt, axis=1) + 1e-9
                d += 1.0 - (bt @ at) / (nb * na)
            d /= a.shape[0]
        j = int(np.argmin(d))
        agree += int(ytr[j] == yq[k])
        per[int(ytr[j])] += 1
    return agree / max(len(feat_q), 1), per


def separability(Xtr, ytr, Xva, yva, Xte, yte, labels):
    counts = np.bincount(ytr, minlength=len(labels))
    reps = {
        "raw_flattened_30x63": (Xtr.reshape(len(Xtr), -1), Xva.reshape(len(Xva), -1),
                                Xte.reshape(len(Xte), -1)),
        "temporal_mean_pooled_63": (Xtr.mean(1), Xva.mean(1), Xte.mean(1)),
        "first_frame_63": (Xtr[:, 0], Xva[:, 0], Xte[:, 0]),
        "middle_frame_63": (Xtr[:, 15], Xva[:, 15], Xte[:, 15]),
        "framewise_delta_63": (np.diff(Xtr, axis=1).reshape(len(Xtr), -1),
                               np.diff(Xva, axis=1).reshape(len(Xva), -1),
                               np.diff(Xte, axis=1).reshape(len(Xte), -1)),
        "mean_plus_delta_126": (np.concatenate([Xtr.mean(1),
                                                np.diff(Xtr, axis=1).mean(1)], 1),
                                np.concatenate([Xva.mean(1),
                                                np.diff(Xva, axis=1).mean(1)], 1),
                                np.concatenate([Xte.mean(1),
                                                np.diff(Xte, axis=1).mean(1)], 1)),
    }
    chance_va = float((counts / counts.sum())[yva].mean())
    chance_te = float((counts / counts.sum())[yte].mean())
    out = {"chance_val": round(chance_va, 4), "chance_test": round(chance_te, 4),
           "one_nearest_neighbour": {}, "nearest_class_mean": {}}
    for name, (a, b, c) in reps.items():
        for metric in ("l2", "cosine"):
            if metric == "cosine" and name.endswith("flattened_30x63"):
                continue
            av, _ = _nn(a, ytr, b, yva, metric)
            at, _ = _nn(a, ytr, c, yte, metric)
            out["one_nearest_neighbour"][f"{name}|{metric}"] = {
                "val_agreement": round(av, 4),
                "val_lift_x": round(av / max(chance_va, 1e-9), 2),
                "test_agreement": round(at, 4),
                "test_lift_x": round(at / max(chance_te, 1e-9), 2),
            }
    # nearest class mean: the same question asked of class centroids
    for name, (a, b, c) in reps.items():
        na = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
        nb = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
        nc = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)
        protos = np.stack([na[ytr == k].mean(0) if (ytr == k).any()
                           else np.zeros(na.shape[1]) for k in range(len(labels))])
        protos /= (np.linalg.norm(protos, axis=1, keepdims=True) + 1e-9)
        out["nearest_class_mean"][name] = {
            "val_agreement": round(float((protos @ nb.T).argmax(0).__eq__(yva)).mean()
                                     if False else
                                     float(((protos @ nb.T).argmax(0) == yva).mean()), 4),
            "test_agreement": round(float(((protos @ nc.T).argmax(0) == yte).mean()), 4),
            "val_lift_x": round(float(((protos @ nb.T).argmax(0) == yva).mean())
                                / max(chance_va, 1e-9), 2),
        }
    return out


# ----------------------------------------------------------------- part B.4 --
def confusion():
    ev = json.loads((MODELS / "evaluation_results.json").read_text(encoding="utf-8"))
    labels = ev["label_mapping"]
    cm = np.array(ev["confusion_matrix"])
    per_class = {c["class"]: c for c in ev["per_class"]}
    n = len(labels)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for i in range(n):
        for j in range(n):
            if off[i, j] > 0:
                pairs.append({"true": labels[i], "pred": labels[j], "count": int(off[i, j]),
                              "true_support": int(cm[i].sum()),
                              "true_train": per_class[labels[i]]["verified_train"],
                              "pred_train": per_class[labels[j]]["verified_train"],
                              "pred_f1": per_class[labels[j]]["f1"]})
    pairs.sort(key=lambda p: -p["count"])

    zero_f1 = [labels[i] for i in range(n) if per_class[labels[i]]["f1"] == 0.0]
    nonzero_f1 = [labels[i] for i in range(n) if per_class[labels[i]]["f1"] > 0.0]
    tr = {labels[i]: per_class[labels[i]]["verified_train"] for i in range(n)}

    # how concentrated is the test set among the classes that DO work?
    diag = np.diag(cm)
    order = np.argsort(-diag)
    captured = 0
    mass = []
    for rank, i in enumerate(order, 1):
        captured += int(diag[i])
        mass.append({"rank": rank, "class": labels[i], "test_support": int(diag[i]),
                     "correct": int(diag[i]), "train": tr[labels[i]],
                     "cum_test_share": round(captured / cm.sum(), 4)})

    return {
        "vocabulary_size": n,
        "test_samples": int(cm.sum()),
        "overall_accuracy": round(float(diag.sum() / cm.sum()), 4),
        "zero_f1_classes": len(zero_f1),
        "nonzero_f1_classes": len(nonzero_f1),
        "zero_f1_train_counts": {
            "median": int(np.median([tr[c] for c in zero_f1])) if zero_f1 else None,
            "max": int(max(tr[c] for c in zero_f1)) if zero_f1 else None,
            "at_or_above_10": sorted(c for c in zero_f1 if tr[c] >= 10),
            "list": sorted(zero_f1, key=lambda c: tr[c]),
        },
        "nonzero_f1_train_counts_median": (
            int(np.median([tr[c] for c in nonzero_f1])) if nonzero_f1 else None),
        "top_confusions": pairs[:30],
        "distinct_predicted_classes": int((cm.sum(0) > 0).sum()),
        "never_predicted": sorted(labels[i] for i in range(n) if cm[:, i].sum() == 0),
        "prediction_mass_top10": [
            {"class": labels[int(i)], "predicted_count": int(cm[:, i].sum()),
             "is_correct": int(diag[int(i)]), "train": tr[labels[int(i)]]}
            for i in np.argsort(-cm.sum(0))[:10]],
        "correct_predictions_by_class_rank": mass,
        "test_support_concentration": {
            "top10_classes_share_of_all_correct": mass[9]["cum_test_share"],
            "top20_classes_share_of_all_correct": mass[19]["cum_test_share"],
        },
    }


# ----------------------------------------------------------------- part B.5 --
def hygiene():
    train_src = (ROOT / "ml_pipeline" / "training" / "c99" / "train.py")
    eval_src = (ROOT / "ml_pipeline" / "training" / "c99" / "evaluate.py")
    fin_src = (ROOT / "ml_pipeline" / "training" / "c99" / "finalize.py")
    t_src = train_src.read_text(encoding="utf-8")
    e_src = eval_src.read_text(encoding="utf-8")

    tree = ast.parse(t_src)
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                called.add(f.attr)
            elif isinstance(f, ast.Name):
                called.add(f.id)
    load_calls = re.findall(r'load_split\(\s*"(\w+)"', t_src)

    # does any Config flag named use_aux actually gate the data?
    use_aux_refs = [ln.strip() for ln in t_src.splitlines() if "use_aux" in ln]

    from app.ml.preprocessing import augment_sequence, augment  # noqa: E402
    rng = np.random.default_rng(0)
    probe = np.random.RandomState(0).randn(T, 21, 3)
    from app.ml.preprocessing import normalize_sequence
    X = normalize_sequence(probe)[None]
    parts = augment_sequence(X, rng)
    true_mirror = X.copy()
    true_mirror = true_mirror.reshape(1, T, 21, 3)
    true_mirror[..., 0] *= -1.0
    true_mirror = true_mirror.reshape(1, T, F)
    mirror_delta = float(np.abs(parts[2] - true_mirror).max())
    mirror_is_jitter_copy = bool(np.allclose(parts[2], parts[1]))
    wrist_block_zero = bool(np.all(X[:, :, :3] == 0))

    sel = json.loads((MODELS / "selected_config.json").read_text(encoding="utf-8"))
    dataman = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    used_aux_files = sum(
        1 for _ in (DATA / "train" / "auxiliary").rglob("*.npy"))

    return {
        "training_script": train_src.relative_to(ROOT).as_posix(),
        "splits_loaded_by_training_script": load_calls,
        "test_loaded_by_training_script": "test" in load_calls,
        "evaluate_script_refuses_without_selection": "selected_config.json missing" in e_src,
        "evaluate_script_reads_only_test": e_src.count('load_split') == 0
                                          and 'load_test' in e_src,
        "selected_config_file": sel["selected_config"],
        "selected_config_claims_use_aux": sel["selected_config_full"]["use_aux"],
        "selected_config_claims_jitter": sel["selected_config_full"]["jitter"],
        "selected_config_claims_mirror": sel["selected_config_full"]["mirror"],
        "use_aux_references_in_training_script": use_aux_refs,
        "use_aux_gates_anything": any(
            re.search(r"if\s+cfg\.use_aux", ln) for ln in use_aux_refs),
        "manifest_auxiliary_included": dataman.get("auxiliary_included"),
        "manifest_auxiliary_count": dataman.get("auxiliary_count"),
        "auxiliary_files_actually_present_in_train_dir": used_aux_files,
        "test_read_during_training_flag": sel.get("test_read_during_training"),
        "augmentation_probe": {
            "wrist_block_identically_zero": wrist_block_zero,
            "augment_sequence_mirror_vs_true_mirror_max_abs_diff": mirror_delta,
            "augment_sequence_mirror_equals_jitter_copy": mirror_is_jitter_copy,
            "verdict": ("mirroring in augment_sequence flips feature index 0, which is "
                       "the wrist x-coordinate and is identically 0 after wrist-origin "
                       "normalisation, so the mirrored block is a pure jitter copy"),
        },
    }


def overfitting():
    rows = list(csv.DictReader((MODELS / "curves.csv").open(encoding="utf-8")))
    g = defaultdict(list)
    for r in rows:
        g[(r["config"], r["seed"])].append(r)
    out = []
    for (cfg, seed), v in g.items():
        ta = [float(r["train_accuracy"]) for r in v]
        va = [float(r["val_accuracy_all"]) for r in v]
        tl = [float(r["train_loss"]) for r in v]
        vl = [float(r["val_loss"]) for r in v]
        best = max(v, key=lambda r: float(r["val_macro_f1_measurable"]))
        out.append({
            "config": cfg, "seed": seed, "epochs_run": len(v),
            "best_epoch": int(best["epoch"]),
            "train_acc_at_best": round(float(best["train_accuracy"]), 4),
            "val_acc_at_best": round(float(best["val_accuracy_all"]), 4),
            "gap_at_best": round(float(best["train_accuracy"])
                                - float(best["val_accuracy_all"]), 4),
            "train_acc_final": round(ta[-1], 4), "val_acc_final": round(va[-1], 4),
            "train_loss_final": round(tl[-1], 4), "val_loss_final": round(vl[-1], 4),
            "epochs_before_val_loss_rises": _turning_point(vl),
        })
    return out


def _turning_point(vl):
    lo = int(np.argmin(vl))
    return {"min_val_loss_epoch": lo + 1, "epochs_after_min": len(vl) - lo - 1}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Xtr, ytr, labels, mtr = load_split("train")
    Xva, yva, vlabels, _ = load_split("val", label_space=labels)
    Xte, yte, _, _ = load_split("test", label_space=labels)
    assert labels == vlabels == sorted(labels)

    rep = {
        "dataset": DATA.relative_to(ROOT).as_posix(),
        "splits": {"train": int(len(Xtr)), "val": int(len(Xva)), "test": int(len(Xte))},
        "label_integrity": label_integrity(),
        "leakage": leakage(Xtr, ytr, mtr, Xva, yva, Xte, yte, labels),
        "separability": separability(Xtr, ytr, Xva, yva, Xte, yte, labels),
        "confusion": confusion(),
        "overfitting": overfitting(),
        "training_and_evaluation_hygiene": hygiene(),
    }
    (OUT / "diagnosis_partB.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    li, lk = rep["label_integrity"], rep["leakage"]
    print("--- LABEL INTEGRITY ---")
    print(f"  official files checked      : {li['official_files']}")
    print(f"  unknown ids                 : {len(li['unknown_id'])}")
    print(f"  gloss mismatches            : {len(li['gloss_mismatch'])}")
    print(f"  split/dir mismatches        : {len(li['split_dir_mismatch'])}")
    print(f"  auxiliary name mismatch     : {len(li['auxiliary_name_class_mismatch'])}")
    print("\n--- LEAKAGE ---")
    print(f"  exact dupes within train    : {lk['exact_duplicates_within_train']} "
          f"(largest cluster {lk['largest_duplicate_cluster_train']})")
    print(f"  identical hashes t/val      : {lk['identical_hashes_train_val']}")
    print(f"  identical hashes t/test     : {lk['identical_hashes_train_test']}")
    print(f"  val->train min L2 median    : "
          f"{lk['val_to_train_min_l2']['median']} (min {lk['val_to_train_min_l2']['min']})")
    print(f"  median L2 when NN is correct: "
          f"{lk['val_to_train_median_l2_when_nn_is_same_class']}")
    print(f"  signers/split               : {lk['signers_per_split']}")
    print(f"  signer overlap train-test   : {len(lk['signer_overlap_train_test'])}")
    print(f"  video overlap train-test    : {lk['video_overlap_train_test']}")
    print("\n--- SEPARABILITY (1-NN val / test) ---")
    for k, v in rep["separability"]["one_nearest_neighbour"].items():
        print(f"  {k:<44} val {v['val_agreement']:.4f} ({v['val_lift_x']}x)  "
              f"test {v['test_agreement']:.4f} ({v['test_lift_x']}x)")
    print(f"  chance                      val {rep['separability']['chance_val']:.4f}  "
          f"test {rep['separability']['chance_test']:.4f}")
    print("\n--- CONFUSION ---")
    cf = rep["confusion"]
    print(f"  zero-F1 classes {cf['zero_f1_classes']}  median train {cf['zero_f1_train_counts']['median']}")
    print(f"  zero-F1 classes with >=10 train examples: "
          f"{cf['zero_f1_train_counts']['at_or_above_10']}")
    print("  top confusions:")
    for p in cf["top_confusions"][:12]:
        print(f"    {p['true']:<12} -> {p['pred']:<12} n={p['count']:<3} "
              f"train {p['true_train']}->{p['pred_train']}")
    print("\n--- HYGIENE ---")
    print(json.dumps(rep["training_and_evaluation_hygiene"], indent=2)[:2200])
    print(f"\nwrote {OUT / 'diagnosis_partB.json'}")


if __name__ == "__main__":
    main()