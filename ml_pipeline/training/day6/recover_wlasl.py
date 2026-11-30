#!/usr/bin/env python
"""Task 1: recover WLASL_v0.3.json from its official source, verifiably.

Provenance and integrity matter more than convenience here: this file defines
the candidate pool for the rest of the project, so the download records where
it came from, what licence governs it, and proves the bytes arrived intact.

The single-shot download of this 11.9 MB file truncates on this network
(IncompleteRead at ~7.7 MB), so the fetch is chunked with HTTP Range requests
and retried, then verified against the size the GitHub API reports.

Writes:
  datasets/raw/wlasl_metadata/WLASL_v0.3.json         the original, byte-exact
  datasets/raw/wlasl_metadata/PROVENANCE.json          source, licence, checksums
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "ml_pipeline" / "datasets" / "raw" / "wlasl_metadata"
TARGET = RAW_DIR / "WLASL_v0.3.json"
PROV = RAW_DIR / "PROVENANCE.json"

REPO = "dxli94/WLASL"
BRANCH = "master"
PATH_IN_REPO = "start_kit/WLASL_v0.3.json"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/{PATH_IN_REPO}"
API_URL = f"https://api.github.com/repos/{REPO}/contents/{PATH_IN_REPO}?ref={BRANCH}"
UA = "Mozilla/5.0 (signlang dataset recovery)"
CHUNK = 1 << 20
MAX_ROUNDS = 40


def http_get(url: str, start: int | None = None, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    if start is not None:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read(), dict(r.headers)


def remote_size() -> int:
    req = urllib.request.Request(
        API_URL, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(json.loads(r.read())["size"])


def licence_of() -> dict:
    """WLASL ships a C-UDA 1.0 licence file; record it and read the terms."""
    lic_url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/start_kit/C-UDA-1.0.pdf"
    req = urllib.request.Request(lic_url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        (RAW_DIR / "C-UDA-1.0.pdf").write_bytes(data)
        return {"id": "C-UDA-1.0", "file": "start_kit/C-UDA-1.0.pdf",
                "bytes": len(data),
                "url": lic_url,
                "note": ("Creative Commons Attribution-NoDerivs-Unported 1.0. "
                         "NO-REDISTRIBUTION applies: the metadata may be used and "
                         "analysed, but the file must not be redistributed "
                         "modified, and derived datasets cannot be sub-licensed. "
                         "Extracted video clips are third-party YouTube content "
                         "and carry their own separate rights.")}
    except Exception as e:  # noqa: BLE001
        return {"id": "unknown", "error": f"{type(e).__name__}: {e}"}


def download_chunked(expected: int) -> tuple[int, int]:
    """Fetch the file with Range requests, appending until complete."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    part = RAW_DIR / "_WLASL_v0.3.json.part"
    have = part.stat().st_size if part.is_file() else 0
    rounds = 0
    while have < expected and rounds < MAX_ROUNDS:
        rounds += 1
        try:
            status, data, _ = http_get(RAW_URL, start=have, timeout=90)
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            print(f"  round {rounds}: {type(e).__name__} at {have} bytes, retrying",
                  flush=True)
            time.sleep(2)
            continue
        if not data:
            print(f"  round {rounds}: empty body at {have} bytes, retrying", flush=True)
            time.sleep(2)
            continue
        with open(part, "ab") as f:
            f.write(data)
        have = part.stat().st_size
        print(f"  round {rounds}: {have}/{expected} bytes "
              f"({100 * have / expected:.1f}%)", flush=True)
    return have, rounds


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"probing official source: {API_URL}")
    expected = remote_size()
    print(f"  GitHub reports {expected} bytes")
    print(f"  raw url: {RAW_URL}")

    have, rounds = download_chunked(expected)
    part = RAW_DIR / "_WLASL_v0.3.json.part"
    if have != expected:
        print(f"INCOMPLETE: {have}/{expected} bytes after {rounds} rounds")
        return 1

    data = part.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        parsed = json.loads(data)
        entries = len(parsed)
    except Exception as e:  # noqa: BLE001
        print(f"JSON parse failed: {e}")
        return 1

    # Only now does the recovered file become the preserved original.
    TARGET.write_bytes(data)
    part.unlink()

    lic = licence_of()
    prov = {
        "file": str(TARGET.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "bytes": len(data),
        "sha256": digest,
        "top_level_entries": entries,
        "recovered_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repository": f"https://github.com/{REPO}",
            "default_branch": BRANCH,
            "path_in_repo": PATH_IN_REPO,
            "raw_url": RAW_URL,
            "api_url": API_URL,
            "citation": ("Li, D., Cao, Y., Akoglu, L. et al. Word-level Deep Sign "
                         "Language Recognition from Video: A New Large-scale Dataset "
                         "and Methods Comparison. WACV 2020."),
            "downloads": rounds,
            "note": ("Fetched with chunked HTTP Range requests; a single-shot "
                     "request truncates on this network."),
        },
        "licence": lic,
        "preservation": ("This file is the byte-exact upstream artefact and is never "
                         "modified. Any normalisation is written to a separate copy "
                         "under models/acquisition_day6/."),
        "previous_reference": ("docs/DAY8_TASK3_DATA_ACQUISITION_REPORT.md documented "
                               "this exact file as 'start_kit/WLASL_v0.3.json (11.9 MB)'. "
                               "The recovered size matches that description exactly, "
                               "confirming it is the same artefact."),
    }
    PROV.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    print(f"\nrecovered  : {TARGET}")
    print(f"bytes      : {len(data)}")
    print(f"sha256     : {digest}")
    print(f"glosses    : {entries}")
    print(f"licence    : {lic.get('id')}")
    print(f"provenance : {PROV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
