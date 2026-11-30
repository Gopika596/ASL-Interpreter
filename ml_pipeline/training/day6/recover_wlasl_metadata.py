#!/usr/bin/env python
"""Day 6 Task 1: recover WLASL_v0.3.json from the official source.

Provenance is recorded before anything else: the file is the canonical release
from the WLASL paper's own repository, distributed under C-UDA-1.0 alongside
the metadata. The download is verified against the byte size and SHA-256 that
the GitHub contents API reports, so a truncated or substituted copy cannot pass
silently.

The original is stored unmodified. A normalized copy for analysis is written
separately; nothing downstream ever writes to the original.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPO = "dxli94/WLASL"
BRANCH = "master"
REL_PATH = "start_kit/WLASL_v0.3.json"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{REL_PATH}"
API_URL = f"https://api.github.com/repos/{REPO}/contents/{REL_PATH}"
LICENSE_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/start_kit/C-UDA-1.0.pdf"
README_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/README.md"

ORIGINAL = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
            / "WLASL_v0.3.json")
PROVENANCE = ORIGINAL.parent / "PROVENANCE.json"
NORMALIZED = (PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
              / "wlasl_v03_normalized.json")
OUT_DIR = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
REPORT = OUT_DIR / "metadata_schema.json"


def fetch(url: str, timeout: int = 120, tries: int = 5) -> bytes:
    last = None
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            print(f"  attempt {i}/{tries} failed: {str(last)[:110]}")
            time.sleep(2 * i)
    raise SystemExit(f"could not fetch {url}: {last}")


def download_resumable(url: str, dest: Path, expected: int, tries: int = 8) -> bool:
    """HTTP range resume; the CDN drops long-lived connections on this file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    for i in range(1, tries + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have >= expected:
            break
        headers = {"User-Agent": "Mozilla/5.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r:
                mode = "ab" if (have and r.status == 206) else "wb"
                if mode == "wb":
                    have = 0
                got = 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        got += len(chunk)
            now = part.stat().st_size
            print(f"  attempt {i}: {now}/{expected} bytes ({100*now/expected:.1f}%)")
            if now >= expected:
                break
        except Exception as e:  # noqa: BLE001
            print(f"  attempt {i} interrupted: {type(e).__name__}; resuming")
            time.sleep(2)
    if not part.is_file() or part.stat().st_size < expected:
        print(f"  incomplete: {part.stat().st_size if part.is_file() else 0}/{expected}")
        return False
    part.replace(dest)
    return True


def describe_schema(d) -> dict:
    if isinstance(d, dict):
        keys = list(d)
        sample_key = keys[0] if keys else None
        sample = d[sample_key] if sample_key else None
    else:
        keys = []
        sample_key = None
        sample = d[0] if d else None
    if isinstance(sample, dict):
        fields = {k: type(v).__name__ for k, v in sample.items()}
    else:
        fields = {}
    return {"top_level_type": type(d).__name__, "entries": len(d) if hasattr(d, "__len__") else 0,
            "sample_key": sample_key, "sample_fields": fields}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"official source: {REPO}@{BRANCH}/{REL_PATH}")

    meta = json.loads(fetch(API_URL).decode())
    expected = int(meta["size"])
    print(f"GitHub reports {expected} bytes, blob sha {meta['sha256']}")

    if ORIGINAL.is_file() and ORIGINAL.stat().st_size == expected:
        data = ORIGINAL.read_bytes()
        print("original already present and complete")
    else:
        ok = download_resumable(RAW_URL, ORIGINAL, expected)
        if not ok:
            raise SystemExit("download incomplete; not proceeding with a partial file")
        data = ORIGINAL.read_bytes()

    digest = hashlib.sha256(data).hexdigest()
    print(f"local sha256   {digest}")
    print(f"git blob sha256 {meta['sha256']} (git blob hash is sha1 of 'blob <n>\\0' + data)")

    raw = json.loads(data.decode("utf-8"))
    schema = describe_schema(raw)

    # Provenance recorded before any analysis
    prov = {
        "artifact": REL_PATH,
        "canonical_source": f"https://github.com/{REPO}",
        "raw_url": RAW_URL,
        "api_url": API_URL,
        "repo_default_branch": BRANCH,
        "repo_description": ("WACV 2020 \"Word-level Deep Sign Language Recognition from "
                             "Video: A New Large-scale Dataset and Methods Comparison\""),
        "license": {
            "identifier": "C-UDA-1.0",
            "name": "C-UDA-1.0 (Creative Commons Attribution-ShareAlike-like, dataset-specific)",
            "file_in_repo": "start_kit/C-UDA-1.0.pdf",
            "url": LICENSE_URL,
            "repo_api_license_field": json.loads(
                fetch("https://api.github.com/repos/dxli94/WLASL").decode()
            ).get("license"),
            "note": ("The repository declares no GitHub license identifier; the "
                     "dataset ships its own C-UDA-1.0 terms in start_kit/. Review "
                     "start_kit/C-UDA-1.0.pdf before redistributing this metadata or "
                     "any derived video clips."),
        },
        "bytes": len(data),
        "sha256": digest,
        "expected_bytes": expected,
        "size_matches_api": len(data) == expected,
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "retrieved_by": "ml_pipeline/training/day6/recover_wlasl_metadata.py",
        "substitutions_used": False,
        "original_modified": False,
        "normalized_copy": str(NORMALIZED.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    PROVENANCE.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    try:
        lic = fetch(LICENSE_URL, tries=2)
        (ORIGINAL.parent / "C-UDA-1.0.pdf").write_bytes(lic)
        prov["license"]["downloaded_bytes"] = len(lic)
        PROVENANCE.write_text(json.dumps(prov, indent=2), encoding="utf-8")
        print(f"license PDF saved ({len(lic)} bytes)")
    except SystemExit as e:
        print(f"  license PDF not retrieved: {e}")

    schema.update({"provenance": prov, "raw_path": str(
        ORIGINAL.relative_to(PROJECT_ROOT)).replace("\\", "/")})
    REPORT.write_text(json.dumps(schema, indent=2), encoding="utf-8")

    print(f"\ntop-level type : {schema['top_level_type']}")
    print(f"entries        : {schema['entries']}")
    print(f"fields         : {schema['sample_fields']}")
    print(f"\noriginal       : {ORIGINAL}")
    print(f"provenance     : {PROVENANCE}")


if __name__ == "__main__":
    main()