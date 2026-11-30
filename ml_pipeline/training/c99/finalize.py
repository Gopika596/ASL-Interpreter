#!/usr/bin/env python
"""Finalise the 99-class selection from an already-completed sweep.

Separated from train.py so a crash in the write step never costs a completed
training run: this reads sweep_results.json, applies the same selection rule
(mean validation macro-F1 over the classes that have validation data), and
writes selected_config.json plus the canonical model and label mapping.

No training happens here and the test split is not read.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sweep", type=Path, default=None)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    sweep_path = args.sweep or (out / "sweep_results.json")

    man = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    results = json.loads(sweep_path.read_text(encoding="utf-8"))

    # exp_100 keys the split scope under measurement_scope; normalise it
    if "selection_scope" not in man:
        pc = man["per_class_counts"]
        man["selection_scope"] = {
            "classes_with_val": [g for g in man["classes"] if pc["val"].get(g, 0) >= 1],
            "classes_without_val": [g for g in man["classes"] if pc["val"].get(g, 0) == 0],
            "classes_with_test": [g for g in man["classes"] if pc["test"].get(g, 0) >= 1],
        }

    # reconcile the declared vocabulary with what the dataset actually holds,
    # exactly as train.py does, so the label mapping matches the model width
    train_glosses = {p.parent.name for p in (data / "train").rglob("*.npy")}
    if set(man["classes"]) != train_glosses:
        dropped = sorted(set(man["classes"]) - train_glosses)
        print(f"reconciling: {len(dropped)} declared classes have no train files "
              f"and are dropped: {dropped}")
        keep = set(man["classes"]) & train_glosses
        man["classes"] = [g for g in man["classes"] if g in keep]
        man["selection_scope"] = {k: [g for g in v if g in keep]
                                  for k, v in man["selection_scope"].items()}
        man["measurement_scope"]["measurable_classes"] = [
            g for g in man["measurement_scope"]["measurable_classes"] if g in keep]
        man["dropped_for_lack_of_train_data"] = dropped
    ranked = sorted(results, key=lambda r: -r["val_macro_f1_measurable_mean"])
    win = ranked[0]

    sel = {
        "experiment": "exp_99",
        "dataset": data.relative_to(ROOT).as_posix(),
        "dataset_variant": man.get("variant"),
        "auxiliary_included": man.get("auxiliary_included", True),
        "auxiliary_count": man.get("auxiliary_count"),
        "num_classes": man["num_classes"],
        "selected_config": win["config"]["name"],
        "selected_config_full": win["config"],
        "selection_metric": (
            "mean validation macro-F1 over the classes that HAVE a validation "
            "example, across seeds; the classes without validation data are "
            "excluded from selection and reported as unmeasurable"),
        "classes_in_selection_scope": len(man["selection_scope"]["classes_with_val"]),
        "classes_without_validation": man["selection_scope"]["classes_without_val"],
        "selection_data": "official MS-ASL val only",
        "test_read_during_training": False,
        "seeds": [s["seed"] for s in win["seeds"]],
        "validation_metrics": {
            "macro_f1_measurable_mean": win["val_macro_f1_measurable_mean"],
            "macro_f1_measurable_std": win["val_macro_f1_measurable_std"],
            "accuracy_all_classes_mean": win["val_accuracy_all_mean"],
            "train_accuracy_mean": win["train_accuracy_mean"],
            "generalization_gap_mean": win["generalization_gap_mean"],
        },
        "checkpoints": {
            f"s{s['seed']}": (out / "checkpoints"
                               / f"{win['config']['name']}_s{s['seed']}.keras"
                               ).relative_to(ROOT).as_posix()
            for s in win["seeds"]},
        "ranking": [{
            "name": r["config"]["name"],
            "val_macro_f1_measurable_mean": r["val_macro_f1_measurable_mean"],
            "val_macro_f1_measurable_std": r["val_macro_f1_measurable_std"],
            "val_accuracy_all_mean": r["val_accuracy_all_mean"],
            "generalization_gap_mean": r["generalization_gap_mean"],
            "per_epoch_runs": len(r["seeds"]),
        } for r in ranked],
    }
    (out / "selected_config.json").write_text(json.dumps(sel, indent=2),
                                              encoding="utf-8")

    # canonical single-seed model + alphabetical label mapping
    first = sel["seeds"][0]
    model_dst = out / "word_model.keras"
    if model_dst.resolve() != (ROOT / sel["checkpoints"][f"s{first}"]).resolve():
        shutil.copy2(ROOT / sel["checkpoints"][f"s{first}"], model_dst)
    (out / "word_labels.json").write_text(json.dumps(man["classes"], indent=2),
                                          encoding="utf-8")

    print(f"selected     : {win['config']['name']}")
    print(f"dataset      : {man['variant']} ({man['split_counts']})")
    print(f"val macroF1  : {win['val_macro_f1_measurable_mean']:.4f} "
          f"+/-{win['val_macro_f1_measurable_std']:.4f} "
          f"(over {len(man['selection_scope']['classes_with_val'])} classes)")
    print(f"val acc (all): {win['val_accuracy_all_mean']:.4f}")
    print(f"gap          : {win['generalization_gap_mean']:+.4f}")
    print(f"checkpoints  : {list(sel['checkpoints'])}")
    print(f"model        : {model_dst.relative_to(ROOT).as_posix()}")
    print(f"labels       : {len(man['classes'])} -> {out / 'word_labels.json'}")
    print("\nranking:")
    for i, r in enumerate(sel["ranking"], 1):
        print(f"  {i}. {r['name']:<26} {r['val_macro_f1_measurable_mean']:.4f} "
              f"+/-{r['val_macro_f1_measurable_std']:.4f} "
              f"gap={r['generalization_gap_mean']:+.4f}")


if __name__ == "__main__":
    main()