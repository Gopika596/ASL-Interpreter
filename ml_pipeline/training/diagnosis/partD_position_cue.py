#!/usr/bin/env python
"""Experiment 1 diagnosis, part D: is the discarded position cue worth keeping?

Read-only probe. No model is trained and nothing outside
ml_pipeline/models/diagnosis/ is written.

`normalize_landmarks` subtracts the wrist origin and divides by palm scale.
That buys translation and scale invariance, but it also throws away where the
hand is in the frame. Many sign pairs differ by location rather than by
handshape, so the question is whether the discarded axis carries class signal.

The raw official .npy files still hold absolute MediaPipe coordinates, so this
can be answered without re-extraction: run the same 1-NN probe on the current
representation and on representations that put the position back.

Official-only, because the auxiliary WLASL files are stored already
wrist-centred and therefore carry no position information at all. That
asymmetry is itself part of the finding.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_100"
CLIPS = ROOT / "ml_pipeline" / "datasets" / "raw" / "msasl100" / "clips"
OUT = ROOT / "ml_pipeline" / "models" / "diagnosis"
T = 30


def load_official(split):
    from app.ml.preprocessing import normalize_sequence, pad_sequence
    d = DATA / split / "official"
    by = defaultdict(list)
    for npy in sorted(d.rglob("*.npy")):
        by[npy.parent.name].append(npy)
    labels = sorted(by)
    l2i = {l: i for i, l in enumerate(labels)}
    raw, cur = [], []
    per_sample = []
    for g in labels:
        for npy in by[g]:
            a = np.load(npy)
            if a.ndim != 3 or a.shape[0] < 5:
                continue
            raw.append(pad_sequence(a, max_len=T))
            cur.append(pad_sequence(normalize_sequence(a), max_len=T))
            per_sample.append(g)
    y = []
    for g in labels:
        for npy in by[g]:
            a = np.load(npy)
            if a.ndim != 3 or a.shape[0] < 5:
                continue
            y.append(l2i[g])
    return np.stack(raw), np.stack(cur), np.array(y), labels, np.array(per_sample)


def reps(raw, cur):
    """Representations under test, all built from the same stored arrays."""
    wrist = raw[:, :, 0, :]                       # (N, T, 3) absolute wrist
    # current representation, verbatim
    a_shape = cur.reshape(len(cur), -1)
    # position added back, compactly: wrist trajectory + its summary
    wrist_traj = wrist.reshape(len(wrist), -1)[:, ::3]          # x only, T steps
    wrist_xy = wrist[..., :2].reshape(len(wrist), -1)
    wrist_xy3 = wrist[..., :2]                                      # (N, T, 2)
    pos_summary = np.concatenate([
        wrist_xy3.mean(1), wrist_xy3.std(1), wrist_xy3.min(1), wrist_xy3.max(1),
        np.linalg.norm(np.diff(wrist_xy3, axis=1), axis=-1).mean(-1, keepdims=True),
    ], 1)
    # absolute landmarks, xy only (MediaPipe z is weakly meaningful)
    abs_xy = raw[..., :2].reshape(len(raw), -1)
    # scale that the current normalisation divides out: palm size per frame
    palm = np.linalg.norm(raw[:, :, 9, :] - raw[:, :, 0, :], axis=-1)   # (N, T)
    # translation-invariant but scale-aware
    shape_noscale = (raw - raw[:, :, 0:1, :]).reshape(len(raw), -1)
    return {
        "current_wrist_centered_palm_scaled_63x30": a_shape,
        "current_plus_wrist_xy_trajectory": np.concatenate([a_shape, wrist_xy], 1),
        "current_plus_wrist_position_summary": np.concatenate([a_shape, pos_summary], 1),
        "current_plus_palm_scale_per_frame": np.concatenate([a_shape, palm], 1),
        "absolute_landmarks_xy": abs_xy,
        "wrist_relative_unscaled": shape_noscale,
    }


def nn(atr, ytr, aqe, yqe, labels):
    aqn = aqe / (np.linalg.norm(aqe, axis=1, keepdims=True) + 1e-9)
    atr_n = atr / (np.linalg.norm(atr, axis=1, keepdims=True) + 1e-9)
    agree = 0
    for k in range(len(aqn)):
        j = int(np.argmax(atr_n @ aqn[k]))
        agree += int(ytr[j] == yqe[k])
    return agree / max(len(aqn), 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_tr, cur_tr, ytr, labels, names_tr = load_official("train")
    raw_va, cur_va, yva, labels_va, names_va = load_official("val")
    train_set = set(labels)
    keep = np.array([g in train_set for g in names_va])
    val_excluded = sorted({g for g in names_va if g not in train_set})
    l2i = {l: i for i, l in enumerate(labels)}
    # re-index val targets into the train label space
    raw_va, cur_va, yva = raw_va[keep], cur_va[keep], np.array(
        [l2i[g] for g in names_va[keep]], dtype=np.int64)

    counts = np.bincount(ytr, minlength=len(labels))
    chance = float((counts / counts.sum())[yva].mean())
    R = reps(raw_tr, cur_tr)
    Q = reps(raw_va, cur_va)

    out = {
        "note": ("official MS-ASL only: the 191 auxiliary files are already "
                 "wrist-centred on disk and carry no absolute position"),
        "train_samples": int(len(raw_tr)),
        "val_samples": int(len(raw_va)),
        "train_classes": len(labels),
        "val_classes": len(set(yva.tolist())),
        "val_classes_excluded_no_official_train": val_excluded,
        "chance_val": round(chance, 4),
        "cosine_1nn_val_agreement": {},
    }
    for name in R:
        a = nn(R[name], ytr, Q[name], yva, labels)
        out["cosine_1nn_val_agreement"][name] = {
            "val_agreement": round(a, 4),
            "val_lift_x": round(a / max(chance, 1e-9), 2),
            "train_dims": int(R[name].shape[1]),
        }

    # how far does the hand actually travel, and does that differ by class?
    wrist = raw_tr[:, :, 0, :2]
    disp = np.linalg.norm(wrist[:, -1] - wrist[:, 0], axis=-1)
    per_class_disp = defaultdict(list)
    for i in range(len(disp)):
        per_class_disp[names_tr[i]].append(disp[i])
    means = {g: round(float(np.mean(v)), 4) for g, v in per_class_disp.items() if len(v) >= 3}
    spread = (max(means.values()) - min(means.values())) if means else 0.0
    out["hand_position"] = {
        "wrist_xy_range_over_dataset": [round(float(wrist[..., 0].min()), 4),
                                        round(float(wrist[..., 0].max()), 4),
                                        round(float(wrist[..., 1].min()), 4),
                                        round(float(wrist[..., 1].max()), 4)],
        "mean_start_to_end_wrist_displacement": round(float(disp.mean()), 4),
        "classes_ge3_samples": len(means),
        "spread_of_class_mean_displacement": round(float(spread), 4),
        "relative_spread": round(float(spread / (disp.mean() + 1e-9)), 3),
    }

    clips = {sp: len(list((CLIPS / sp).rglob("*.mp4"))) for sp in ("train", "val", "test")
             if (CLIPS / sp).is_dir()}
    out["raw_clips_available_for_reextraction"] = {
        "clips_per_split": clips,
        "implication": ("the corpus can be re-extracted with two hands, absolute "
                        "position and duration preserved, but any extractor change "
                        "must be applied identically to train, val AND test or the "
                        "comparison against the recorded baseline is invalid"),
    }

    (OUT / "diagnosis_partD.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"train {len(raw_tr)} / val {len(raw_va)}  chance {chance:.4f}")
    for k, v in out["cosine_1nn_val_agreement"].items():
        print(f"  {k:<46} dims={v['train_dims']:<6} val {v['val_agreement']:.4f} "
              f"({v['val_lift_x']}x)")
    print(json.dumps(out["hand_position"], indent=1))
    print(json.dumps(out["raw_clips_available_for_reextraction"], indent=1))
    print(f"\nwrote {OUT / 'diagnosis_partD.json'}")


if __name__ == "__main__":
    main()