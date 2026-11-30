#!/usr/bin/env python
"""Signer-grouped cross-validation training for the isolated WLASL-98 experiment."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, top_k_accuracy_score  # noqa: E402
from tensorflow.keras import callbacks, layers, models  # noqa: E402

from app.ml.preprocessing import augment_sequence, normalize_sequence, pad_sequence  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "ml_pipeline" / "datasets" / "processed" / "wlasl98_experimental"
OUT_DIR = ROOT / "ml_pipeline" / "models" / "wlasl98_experimental"
T, F = 30, 63


@dataclass
class Config:
    name: str
    hidden: int = 128
    layers_n: int = 2
    dropout: float = 0.3
    l2_kernel: float = 0.0
    l2_recurrent: float = 0.0
    class_weighting: str = "balanced"
    jitter: bool = True
    mirror: bool = False
    lr: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 140
    patience: int = 12
    rationale: str = ""


CONFIGS = [
    Config("v1_jitter", class_weighting="balanced", jitter=True, mirror=False),
    Config("v3_sqrtweights", class_weighting="sqrt_balanced", jitter=True, mirror=False,
           dropout=0.4, l2_kernel=1e-4, l2_recurrent=1e-4),
    Config("v6_small", hidden=64, class_weighting="sqrt_balanced", jitter=True, mirror=False,
           dropout=0.5, l2_kernel=1e-3, l2_recurrent=1e-3),
]


def read_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def atomic_write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_fold(split_file: Path, label_space, root: Path):
    items = read_jsonl(split_file)
    by = defaultdict(list)
    for it in items:
        by[it["label"]].append(it)
    l2i = {l: i for i, l in enumerate(label_space)}
    X, y, present = [], [], []
    for g in label_space:
        if g not in by:
            continue
        for it in by[g]:
            p = root / it["path"]
            s = np.load(p)
            if s.ndim == 1:
                s = s.reshape(s.shape[0], -1, 3)
            if s.shape[0] < 5:
                continue
            if s.ndim == 3 and s.shape[1:] == (21, 3):
                feat = pad_sequence(normalize_sequence(s), max_len=T)
            elif s.ndim == 2 and s.shape[1] == F:
                feat = pad_sequence(s.astype(np.float32), max_len=T)
            else:
                raise ValueError(f"unexpected shape {s.shape}")
            X.append(feat.astype(np.float32))
            y.append(l2i[g])
        present.append(g)
    if not X:
        return (np.empty((0, T, F), np.float32), np.array([], np.int64), label_space, present)
    return np.stack(X).astype(np.float32), np.array(y, np.int64), label_space, present


class ValF1(callbacks.Callback):
    def __init__(self, X, y, labels, path, scorable_idxs, patience, state_path: Path | None = None):
        super().__init__()
        self.X, self.y, self.labels = X, y, labels
        self.path, self.idxs, self.patience = path, scorable_idxs, patience
        self.state_path = state_path
        self.best, self.best_epoch, self.wait, self.hist = -1.0, None, 0, []

    def restore_state(self, state: dict):
        self.best = float(state.get("best", -1.0))
        be = state.get("best_epoch")
        self.best_epoch = int(be) if be is not None else None
        self.wait = int(state.get("wait", 0))
        self.hist = list(state.get("per_epoch", []))

    def _persist(self, finished: bool = False, stopped_early: bool = False):
        if not self.state_path:
            return
        atomic_write_json(self.state_path, {
            "best": self.best,
            "best_epoch": self.best_epoch,
            "wait": self.wait,
            "epochs_completed": len(self.hist),
            "per_epoch": self.hist,
            "finished": finished,
            "stopped_early": stopped_early,
        })

    def on_epoch_end(self, epoch, logs=None):
        prob = self.model.predict(self.X, batch_size=512, verbose=0)
        yp = prob.argmax(1)
        idxs = self.idxs if self.idxs else sorted(set(self.y.tolist()))
        mf = float(f1_score(self.y, yp, labels=idxs, average="macro", zero_division=0))
        acc = float((yp == self.y).mean()) if len(self.y) else 0.0
        self.hist.append({
            "epoch": epoch + 1,
            "train_loss": float((logs or {}).get("loss", np.nan)),
            "train_accuracy": float((logs or {}).get("accuracy", np.nan)),
            "val_loss": float((logs or {}).get("val_loss", np.nan)),
            "val_accuracy_all_present": acc,
            "val_macro_f1_scorable": mf,
        })
        if mf > self.best:
            self.best, self.best_epoch, self.wait = mf, epoch + 1, 0
            self.model.save(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True
        self._persist()


def build_model(cfg, n):
    rk = tf.keras.regularizers.l2(cfg.l2_kernel) if cfg.l2_kernel > 0 else None
    rr = tf.keras.regularizers.l2(cfg.l2_recurrent) if cfg.l2_recurrent > 0 else None
    blocks = [layers.Input(shape=(T, F)), layers.Masking(mask_value=0.0)]
    for i in range(cfg.layers_n):
        blocks.append(layers.LSTM(cfg.hidden, return_sequences=i < cfg.layers_n - 1,
                                  kernel_regularizer=rk, recurrent_regularizer=rr))
        blocks.append(layers.Dropout(cfg.dropout))
    blocks.append(layers.Dense(n, activation="softmax", kernel_regularizer=rk))
    m = models.Sequential(blocks)
    m.compile(optimizer=tf.keras.optimizers.Adam(cfg.lr),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def class_weights_fn(cfg, y, n):
    if cfg.class_weighting == "none":
        return None
    c = np.maximum(np.bincount(y, minlength=n).astype(np.float64), 1.0)
    w = y.size / (n * c)
    if cfg.class_weighting == "sqrt_balanced":
        w = np.sqrt(w)
    return {i: float(w[i]) for i in range(n)}


def evaluate_fold(model, X, y, labels, scorable_idxs):
    if len(y) == 0:
        return {"error": "empty_eval_set"}
    prob = model.predict(X, batch_size=512, verbose=0)
    yp = prob.argmax(1)
    idxs = scorable_idxs if scorable_idxs else sorted(set(y.tolist()))
    present_idxs = sorted(set(y.tolist()))
    k5 = min(5, prob.shape[1])
    try:
        top5 = float(top_k_accuracy_score(y, prob, k=k5, labels=list(range(prob.shape[1]))))
    except Exception:
        top5 = None
    per_class = []
    for i in present_idxs:
        mask = y == i
        support = int(mask.sum())
        pred_i = yp == i
        tp = int((mask & pred_i).sum())
        fp = int((~mask & pred_i).sum())
        fn = int((mask & ~pred_i).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1c = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class.append({
            "label": labels[i], "index": i, "support": support,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1c, 4),
            "scorable": i in idxs,
        })
    cm = confusion_matrix(y, yp, labels=present_idxs)
    return {
        "samples": int(len(y)),
        "classes_present_in_eval": len(present_idxs),
        "scorable_classes": len(idxs),
        "top1_accuracy_all_present": round(float(accuracy_score(y, yp)), 4),
        "macro_f1_scorable": round(float(f1_score(y, yp, labels=idxs, average="macro", zero_division=0)), 4),
        "macro_f1_present": round(float(f1_score(y, yp, labels=present_idxs, average="macro", zero_division=0)), 4),
        "weighted_f1_present": round(float(f1_score(y, yp, labels=present_idxs, average="weighted", zero_division=0)), 4),
        "top5_accuracy_present": round(top5, 4) if top5 is not None else None,
        "per_class": per_class,
        "confusion_matrix_labels": [labels[i] for i in present_idxs],
        "confusion_matrix": cm.tolist(),
    }


def ckpt_rel(ck: Path) -> str:
    try:
        return ck.relative_to(ROOT).as_posix()
    except ValueError:
        return ck.resolve().relative_to(ROOT).as_posix()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 7])
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="resume from per-run history/checkpoint if incomplete")
    args = ap.parse_args()

    cv = json.loads((args.data_dir / "cv_folds.json").read_text(encoding="utf-8"))
    labels = cv["labels"]
    n = len(labels)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "checkpoints").mkdir(exist_ok=True)
    (args.out_dir / "cv_results").mkdir(exist_ok=True)

    cfgs = [c for c in CONFIGS if args.configs is None or c.name in args.configs]
    if not cfgs:
        raise SystemExit(f"no matching configs; available: {[c.name for c in CONFIGS]}")
    for c in cfgs:
        if args.max_epochs:
            c.max_epochs = args.max_epochs
    fold_ids = args.folds if args.folds is not None else [f["fold"] for f in cv["folds"]]
    all_results = []

    print(f"WLASL-98 training: classes={n} configs={[c.name for c in cfgs]} seeds={args.seeds} folds={fold_ids}", flush=True)
    for cfg in cfgs:
        cfg_res = {"config": asdict(cfg), "folds": []}
        for fold_i in fold_ids:
            Xtr, ytr, _, _ = load_fold(args.data_dir / "folds" / f"fold_{fold_i}_train.jsonl", labels, ROOT)
            Xva, yva, _, _ = load_fold(args.data_dir / "folds" / f"fold_{fold_i}_val.jsonl", labels, ROOT)
            scorable = sorted(set(ytr.tolist()) & set(yva.tolist()))
            print(f"Fold {fold_i}: train={Xtr.shape} y=[{int(ytr.min())},{int(ytr.max())}] val={Xva.shape} y=[{int(yva.min())},{int(yva.max())}] scorable={len(scorable)}", flush=True)
            seed_runs = []
            for sd in args.seeds:
                random.seed(sd)
                np.random.seed(sd)
                tf.random.set_seed(sd)
                parts, ys = [Xtr], [ytr]
                if cfg.jitter or cfg.mirror:
                    a = augment_sequence(Xtr, np.random.default_rng(seed=sd))
                    n0 = Xtr.shape[0]
                    if cfg.jitter:
                        parts.append(a[n0:2 * n0])
                        ys.append(ytr)
                    if cfg.mirror:
                        parts.append(a[2 * n0:3 * n0])
                        ys.append(ytr)
                Xfit, yfit = np.concatenate(parts), np.concatenate(ys)
                assert Xfit.shape[1:] == (T, F) and Xva.shape[1:] == (T, F)
                assert 0 <= int(yfit.min()) and int(yfit.max()) < n
                assert 0 <= int(yva.min()) and int(yva.max()) < n

                run_tag = f"{cfg.name}_fold{fold_i}_s{sd}"
                ck = args.out_dir / "checkpoints" / f"{run_tag}.keras"
                state_path = args.out_dir / "cv_results" / f"{run_tag}_history.json"
                det_path = args.out_dir / "cv_results" / f"{run_tag}.json"
                ck_rel_path = ckpt_rel(ck)

                initial_epoch = 0
                cb = ValF1(Xva, yva, labels, str(ck), scorable, cfg.patience, state_path=state_path)
                m = None
                if args.resume and state_path.is_file() and ck.is_file():
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                    done = int(state.get("epochs_completed", 0))
                    best_epoch = state.get("best_epoch")
                    wait = int(state.get("wait", 0))
                    finished = bool(state.get("finished", False)) or (best_epoch is not None and wait >= cfg.patience) or (done >= cfg.max_epochs)
                    if finished and det_path.is_file():
                        print(f"  {run_tag}: already complete (epochs={done}, best_epoch={best_epoch}); skipping fit", flush=True)
                        ev = json.loads(det_path.read_text(encoding="utf-8"))
                        seed_runs.append({
                            "seed": sd, "best_epoch": ev.get("best_epoch"), "epochs_completed": ev.get("epochs_completed"),
                            "top1_accuracy_all_present": ev.get("top1_accuracy_all_present"),
                            "macro_f1_scorable": ev.get("macro_f1_scorable"),
                            "top5_accuracy_present": ev.get("top5_accuracy_present"),
                            "scorable_classes": ev.get("scorable_classes"),
                            "classes_present_in_eval": ev.get("classes_present_in_eval"),
                            "samples": ev.get("samples"),
                            "val_loss_best_epoch": ev.get("val_loss_best_epoch"),
                            "train_loss_best_epoch": ev.get("train_loss_best_epoch"),
                            "checkpoint": ev.get("checkpoint", ck_rel_path),
                        })
                        continue
                    if 0 < done < cfg.max_epochs:
                        m = models.load_model(str(ck))
                        cb.restore_state(state)
                        initial_epoch = done
                        print(f"  {run_tag}: resuming from epoch {initial_epoch} (best_epoch={cb.best_epoch} best={cb.best:.6f} wait={cb.wait})", flush=True)

                if m is None:
                    m = build_model(cfg, n)

                print(f"  {cfg.name} fold {fold_i} seed {sd}: Xfit={Xfit.shape} yfit={yfit.shape} val={Xva.shape} yva={yva.shape} train_aug={cfg.jitter or cfg.mirror} val_deterministic=True initial_epoch={initial_epoch}", flush=True)
                t0 = time.time()
                m.fit(Xfit, yfit, validation_data=(Xva, yva), epochs=cfg.max_epochs,
                      initial_epoch=initial_epoch,
                      batch_size=cfg.batch_size, class_weight=class_weights_fn(cfg, ytr, n),
                      callbacks=[cb, callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min",
                                                                factor=0.5, patience=3, min_lr=1e-5, verbose=0)],
                      verbose=0, shuffle=True)
                cb._persist(finished=True, stopped_early=bool(getattr(m, "stop_training", False)))

                best = models.load_model(str(ck))
                ev = evaluate_fold(best, Xva, yva, labels, scorable)
                best_hist = next((h for h in cb.hist if h["epoch"] == cb.best_epoch), cb.hist[-1] if cb.hist else {})
                ev.update({"seed": sd, "best_epoch": cb.best_epoch, "epochs_completed": len(cb.hist),
                           "seconds": round(time.time() - t0, 1), "params": int(best.count_params()),
                           "train_samples_fit": int(len(yfit)), "train_samples_base": int(len(ytr)),
                           "val_loss_best_epoch": best_hist.get("val_loss"),
                           "train_loss_best_epoch": best_hist.get("train_loss"),
                           "per_epoch": cb.hist, "checkpoint": ck_rel_path,
                           "history_file": ckpt_rel(state_path)})
                det_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")
                with (args.out_dir / "cv_results" / f"{run_tag}_confusion.csv").open("w", newline="", encoding="utf-8") as fcsv:
                    w = csv.writer(fcsv)
                    hdr = ev["confusion_matrix_labels"]
                    w.writerow(["true\\pred"] + hdr)
                    for lab, row in zip(hdr, ev["confusion_matrix"]):
                        w.writerow([lab] + row)
                with (args.out_dir / "cv_results" / f"{run_tag}_per_class.csv").open("w", newline="", encoding="utf-8") as fcsv:
                    w = csv.writer(fcsv)
                    w.writerow(["label", "index", "support", "precision", "recall", "f1", "scorable"])
                    for r in ev["per_class"]:
                        w.writerow([r["label"], r["index"], r["support"], r["precision"], r["recall"], r["f1"], r["scorable"]])
                seed_runs.append({
                    "seed": sd, "best_epoch": cb.best_epoch, "epochs_completed": len(cb.hist),
                    "top1_accuracy_all_present": ev["top1_accuracy_all_present"],
                    "macro_f1_scorable": ev["macro_f1_scorable"],
                    "top5_accuracy_present": ev["top5_accuracy_present"],
                    "scorable_classes": ev["scorable_classes"],
                    "classes_present_in_eval": ev["classes_present_in_eval"],
                    "samples": ev["samples"],
                    "val_loss_best_epoch": ev["val_loss_best_epoch"],
                    "train_loss_best_epoch": ev["train_loss_best_epoch"],
                    "checkpoint": ck_rel_path,
                })
                print(f"  RESULT {run_tag}: epochs={len(cb.hist)} best_epoch={cb.best_epoch} train_loss={ev['train_loss_best_epoch']} val_loss={ev['val_loss_best_epoch']} top1={ev['top1_accuracy_all_present']:.4f} top5={ev['top5_accuracy_present']} macroF1_scorable={ev['macro_f1_scorable']:.4f} scorable={ev['scorable_classes']} ckpt={ck_rel_path}", flush=True)
            cfg_res["folds"].append({
                "fold": fold_i, "scorable_classes": len(scorable),
                "val_samples": int(len(yva)), "train_samples_base": int(len(ytr)),
                "seeds": seed_runs,
                "macro_f1_scorable_mean": round(float(np.mean([s["macro_f1_scorable"] for s in seed_runs])), 4),
                "top1_mean": round(float(np.mean([s["top1_accuracy_all_present"] for s in seed_runs])), 4),
            })
        all_results.append(cfg_res)
        (args.out_dir / "sweep_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    (args.out_dir / "coverage_report.json").write_text(json.dumps({
        "experiment": "wlasl98_experimental", "num_classes": n,
        "unsupported_target_labels": json.loads((args.data_dir / "label_mapping.json").read_text(encoding="utf-8"))["unsupported_target_labels"],
        "cv": json.loads((args.data_dir / "cv_folds_summary.json").read_text(encoding="utf-8")),
        "no_masl_combined": True, "no_random_sample_split": True, "signer_grouped": True,
    }, indent=2), encoding="utf-8")
    (args.out_dir / "selected_config.json").write_text(json.dumps({
        "experiment": "wlasl98_experimental",
        "selection_metric": "mean fold macro-F1 over scorable classes (coverage-qualified signer-grouped CV)",
        "test_read_during_training": False, "final100_modified": False, "results": all_results,
    }, indent=2), encoding="utf-8")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
