#!/usr/bin/env python
"""Finalise the exp_24 experiment directory.

Promotes the validation-selected checkpoint to the canonical
`word_model.keras` / `word_labels.json` pair so the experiment is loadable the
same way as every other model in the repo, and records a single manifest of
what the experiment contains.

Writes only inside ml_pipeline/models/exp_24/.
"""
import hashlib
import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24"
SELECTED = OUT_DIR / "selected_config.json"
DATA_MANIFEST = OUT_DIR / "dataset_manifest.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sel = json.loads(SELECTED.read_text(encoding="utf-8"))
    dm = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    ckpt = Path(sel["checkpoint"])
    if not ckpt.is_absolute():
        ckpt = PROJECT_ROOT / ckpt

    model_dst = OUT_DIR / "word_model.keras"
    if model_dst.resolve() != ckpt.resolve():
        shutil.copy2(ckpt, model_dst)

    # Label order is alphabetical (train_exp24.py uses sorted(set(labels))).
    labels_dst = OUT_DIR / "word_labels.json"
    labels_dst.write_text(json.dumps(dm["classes"], indent=2), encoding="utf-8")

    files = {}
    for f in sorted(OUT_DIR.rglob("*")):
        if f.is_file() and "integrity_baseline" not in f.name:
            files[str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")] = {
                "bytes": f.stat().st_size, "sha256": sha256(f),
            }

    manifest = {
        "experiment": "exp_24",
        "purpose": ("Day 4 experimental model. Isolated from every existing model, "
                    "manifest and official split."),
        "requested_class_count": 32,
        "actual_class_count": dm["num_classes"],
        "why_fewer_than_32": (
            "Only 38 of 100 classes reach 10 total MS-ASL samples. Of those 38, "
            "14 have fewer than 10 train samples or zero validation samples, so "
            "they cannot be trained and checkpoint-selected on without the metric "
            "measuring data scarcity rather than model quality. The largest "
            "defensible subset is therefore 24 classes, which is exactly the "
            "existing V3-24 vocabulary."
        ),
        "selected_config": sel["selected_config"]["name"],
        "selection_metric": sel["selection_metric"],
        "labels": dm["classes"],
        "split_counts": dm["split_counts"],
        "duplicates_removed": dm["duplicates_removed"]["count"],
        "canonical_model": str(model_dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "canonical_labels": str(labels_dst.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha256(model_dst),
        "files": files,
    }
    (OUT_DIR / "EXPERIMENT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"model  : {model_dst.name} ({model_dst.stat().st_size} B)")
    print(f"labels : {len(dm['classes'])} classes -> {labels_dst.name}")
    print(f"config : {sel['selected_config']['name']}")
    print(f"sha256 : {manifest['checkpoint_sha256'][:32]}...")
    print(f"artifacts tracked: {len(files)}")


if __name__ == "__main__":
    main()
