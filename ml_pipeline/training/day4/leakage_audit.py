#!/usr/bin/env python
"""Task 1/4: full-dataset leakage and duplicate audit.

Scans every .npy under msasl100/ and reports:
  - byte-identical files within a split (over-sampling artifacts)
  - byte-identical files ACROSS splits (train/val/test leakage)
  - near-duplicates via a cheap fingerprint (per-frame landmark energy vector)
  - how many of those land inside the exp_24 candidate pool
Read-only.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MSASL_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "msasl100"
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "exp_24" / "leakage_audit.json"


def fingerprint(arr: np.ndarray) -> bytes:
    """Cheap perceptual fingerprint: coarse quantised motion-energy profile."""
    xy = arr[:, :, :2].astype(np.float64)            # (30, 21, 2)
    v = np.linalg.norm(np.diff(xy, axis=0), axis=-1)  # (29, 21) per-landmark speed
    prof = v.mean(axis=1)                              # (29,)
    q = np.round(prof / max(prof.max(), 1e-6) * 50).astype(np.int16)
    return q.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path,
                    default=PROJECT_ROOT / "ml_pipeline" / "datasets" / "processed" / "exp_24")
    args = ap.parse_args()

    candidates = set()
    if args.candidate.is_dir():
        for split_dir in ("train", "val", "test"):
            d = args.candidate / split_dir
            if d.is_dir():
                for cls in d.iterdir():
                    if cls.is_dir():
                        for f in cls.glob("*.npy"):
                            candidates.add(str(f.resolve()))

    by_digest = defaultdict(list)
    by_fp = defaultdict(list)
    total = 0

    for split in ("train", "val", "test"):
        split_dir = MSASL_DIR / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.glob("*.npy")):
                total += 1
                raw = f.read_bytes()
                digest = hashlib.sha1(raw).hexdigest()
                rel = str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")
                by_digest[digest].append((rel, split, cls_dir.name))
                try:
                    arr = np.load(f)
                    by_fp[fingerprint(arr)].append((rel, split, cls_dir.name))
                except Exception:  # noqa: BLE001
                    pass

    intra = {d: v for d, v in by_digest.items() if len(v) > 1}
    cross = {d: v for d, v in intra.items() if len({s for _, s, _ in v}) > 1}
    cross_class = {d: v for d, v in intra.items() if len({c for _, _, c in v}) > 1}

    near = {}
    for fp, v in by_fp.items():
        if len(v) > 1:
            digests = {hashlib.sha1((PROJECT_ROOT / p).read_bytes()).hexdigest() for p, _, _ in v}
            if len(digests) > 1:  # perceptually identical but not byte-identical
                near[fp.hex()] = v

    near_cross_split = {
        k: v for k, v in near.items() if len({s for _, s, _ in v}) > 1
    }

    def resolve(p):
        return str((PROJECT_ROOT / p).resolve()).replace("\\", "/")

    intra_in_cand = [v for v in intra.values() if any(resolve(p) in candidates for p, _, _ in v)]
    cross_in_cand = [v for v in cross.values() if any(resolve(p) in candidates for p, _, _ in v)]
    near_cross_in_cand = [
        v for v in near_cross_split.values() if any(resolve(p) in candidates for p, _, _ in v)
    ]

    report = {
        "source": str(MSASL_DIR.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "total_files_scanned": total,
        "candidate_pool_size": len(candidates),
        "byte_identical_groups_total": len(intra),
        "byte_identical_groups_cross_split": len(cross),
        "byte_identical_groups_cross_class": len(cross_class),
        "near_duplicate_groups_total": len(near),
        "near_duplicate_groups_cross_split": len(near_cross_split),
        "candidate_pool": {
            "byte_identical_groups": len(intra_in_cand),
            "byte_identical_groups_cross_split": len(cross_in_cand),
            "near_duplicate_groups_cross_split": len(near_cross_in_cand),
            "details_intra": intra_in_cand,
            "details_cross_split": cross_in_cand,
            "details_near_cross_split": near_cross_in_cand,
        },
    }

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("candidate_pool",)}, indent=2))
    print("\ncandidate pool:")
    print(json.dumps({k: v for k, v in report["candidate_pool"].items()
                      if not k.startswith("details_")}, indent=2))
    for d in report["candidate_pool"]["details_cross_split"]:
        print("  CROSS-SPLIT BYTE DUP:", d)
    for d in report["candidate_pool"]["details_intra"][:10]:
        print("  INTRA BYTE DUP:", d)
    print(f"report: {OUT}")


if __name__ == "__main__":
    main()
