#!/usr/bin/env python
"""Snapshot / verify integrity of pre-existing models, manifests and datasets.

Writes a JSON baseline of sha256 + size + mtime for every artifact that
Day 4 must NOT modify. Run `--snapshot` before any Day 4 work and
`--verify` afterwards to prove nothing regressed.

Day 4 only ever writes into:
  ml_pipeline/datasets/processed/exp_24/
  ml_pipeline/models/exp_24/
  ml_pipeline/datasets/raw/northtexas_day4/
  ml_pipeline/datasets/processed/northtexas_day4/
Any new path found by --verify is reported separately as ADDED (additive,
non-destructive) rather than MODIFIED.
"""
import argparse
import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASELINE_PATH = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "integrity_baseline.json"

MODELS_DIR = PROJECT_ROOT / "ml_pipeline" / "models"
MANIFESTS_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "manifests"
PROCESSED_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed"
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw"

# Paths Day 4 is allowed to create. Excluded from "MODIFIED" checks.
ALLOWED_NEW_PREFIXES = (
    "ml_pipeline/models/exp_24",
    "ml_pipeline/datasets/processed/exp_24",
    "ml_pipeline/datasets/processed/northtexas_day4",
    "ml_pipeline/datasets/raw/northtexas_day4",
    "ml_pipeline/training/day4",
)

# Individual existing artifacts that Day 4 must never touch.
PROTECTED_MODELS = [
    "v1", "v2", "v3_24", "v4_24", "v4_mirror_24", "v5_24",
    "v5_selective_mirror_24", "v6_24", "v7_regularized_small",
    "baseline_100", "exp_16",
]
PROTECTED_MANIFESTS = sorted(p.name for p in MANIFESTS_DIR.glob("*.json"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_entry(path: Path) -> dict:
    st = path.stat()
    return {
        "size_bytes": st.st_size,
        "sha256": sha256(path),
        "mtime": st.st_mtime,
    }


def is_allowed_new(rel: str) -> bool:
    rel = rel.replace("\\", "/")
    return any(rel.startswith(p) for p in ALLOWED_NEW_PREFIXES)


def snapshot() -> dict:
    models = {}
    for d in sorted(MODELS_DIR.iterdir()):
        if not d.is_dir() or d.name == "exp_24":
            continue
        files = {}
        for f in sorted(d.rglob("*")):
            if f.is_file():
                files[str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")] = file_entry(f)
        models[d.name] = files

    manifests = {}
    for name in PROTECTED_MANIFESTS:
        f = MANIFESTS_DIR / name
        if f.is_file():
            manifests[name] = file_entry(f)

    processed = {}
    for d in sorted(PROCESSED_DIR.iterdir()):
        if not d.is_dir() or d.name in ("exp_24", "northtexas_day4"):
            continue
        files = {}
        for f in sorted(d.rglob("*")):
            if f.is_file():
                files[str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")] = file_entry(f)
        processed[d.name] = files

    raw_top = {}
    for d in sorted(RAW_DIR.iterdir()):
        if not d.is_dir() or d.name == "northtexas_day4":
            continue
        raw_top[d.name] = {
            str(f.relative_to(PROJECT_ROOT)).replace("\\", "/"): file_entry(f)
            for f in sorted(d.rglob("*")) if f.is_file()
        }

    return {
        "models": models,
        "manifests": manifests,
        "processed_datasets": processed,
        "raw_datasets": raw_top,
        "protected_model_dirs": PROTECTED_MODELS,
        "protected_manifest_files": PROTECTED_MANIFESTS,
    }


def verify() -> int:
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    cur = snapshot()

    modified, missing, added = [], [], []

    def walk(section_old, section_new, group):
        old_files, new_files = section_old, section_new
        for rel, meta in old_files.items():
            if rel not in new_files:
                missing.append(f"{group}:{rel}")
            elif new_files[rel]["sha256"] != meta["sha256"]:
                modified.append(f"{group}:{rel}")
        for rel in new_files:
            if rel not in old_files and not is_allowed_new(rel):
                added.append(f"{group}:{rel}")

    for name, files in base["models"].items():
        walk(files, cur["models"].get(name, {}), f"models/{name}")
    for name, meta in base["manifests"].items():
        cur_meta = cur["manifests"].get(name)
        if cur_meta is None:
            missing.append(f"manifests:{name}")
        elif cur_meta["sha256"] != meta["sha256"]:
            modified.append(f"manifests:{name}")
    for name, files in base["processed_datasets"].items():
        walk(files, cur["processed_datasets"].get(name, {}), f"processed/{name}")
    for name, files in base["raw_datasets"].items():
        walk(files, cur["raw_datasets"].get(name, {}), f"raw/{name}")

    # exp_16 / existing model dirs must still exist with the same file count.
    model_dir_status = {}
    for name in base["protected_model_dirs"]:
        expected = len(base["models"].get(name, {}))
        actual = len(cur["models"].get(name, {}))
        model_dir_status[name] = {
            "baseline_files": expected,
            "current_files": actual,
            "intact": expected == actual and expected > 0,
        }

    report = {
        "modified_count": len(modified),
        "missing_count": len(missing),
        "added_unexpected_count": len(added),
        "modified": modified[:50],
        "missing": missing[:50],
        "added_unexpected": added[:50],
        "protected_model_dirs": model_dir_status,
        "all_models_intact": all(v["intact"] for v in model_dir_status.values()),
        "pass": not modified and not missing and not added
                and all(v["intact"] for v in model_dir_status.values()),
    }
    out = BASELINE_PATH.with_name("integrity_verification.json")
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"MODIFIED:            {len(modified)}")
    print(f"MISSING:              {len(missing)}")
    print(f"ADDED (unexpected):   {len(added)}")
    print(f"ALL MODELS INTACT:    {report['all_models_intact']}")
    print(f"VERDICT:              {'PASS' if report['pass'] else 'FAIL'}")
    print(f"Report:               {out}")
    for m in modified[:20]:
        print(f"  MODIFIED {m}")
    for m in missing[:20]:
        print(f"  MISSING  {m}")
    for a in added[:20]:
        print(f"  ADDED    {a}")
    return 0 if report["pass"] else 1


def main():
    p = argparse.ArgumentParser(description="Day 4 artifact integrity snapshot/verify")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--snapshot", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()

    if args.snapshot:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        snap = snapshot()
        BASELINE_PATH.write_text(json.dumps(snap, indent=2), encoding="utf-8")
        n_models = sum(len(v) for v in snap["models"].values())
        n_proc = sum(len(v) for v in snap["processed_datasets"].values())
        n_raw = sum(len(v) for v in snap["raw_datasets"].values())
        print(f"Baseline written: {BASELINE_PATH}")
        print(f"  model dirs:       {len(snap['models'])} ({n_models} files)")
        print(f"  manifests:        {len(snap['manifests'])}")
        print(f"  processed dirs:   {len(snap['processed_datasets'])} ({n_proc} files)")
        print(f"  raw dirs:         {len(snap['raw_datasets'])} ({n_raw} files)")
        raise SystemExit(0)
    raise SystemExit(verify())


if __name__ == "__main__":
    main()
