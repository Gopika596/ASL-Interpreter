#!/usr/bin/env python
"""Task 2: probe every WLASL source host for liveness before planning downloads.

WLASL was published in 2020 and points at many long-lived third-party sites.
Whether those hosts still serve video determines the entire Day 6 acquisition
plan, and guessing would waste hours of download time.

Probes a bounded sample per source with a HEAD request falling back to a short
ranged GET, and records status, content type and byte length.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
NORM = (PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6"
        / "wlasl_normalized.json")
OUT = PROJECT_ROOT / "ml_pipeline" / "models" / "acquisition_day6" / "source_liveness.json"
UA = "Mozilla/5.0 (signlang dataset recovery)"
SAMPLE_PER_SOURCE = 4
TIMEOUT = 20


def probe(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return {"ok": True, "status": r.status,
                    "content_type": r.headers.get("Content-Type", ""),
                    "length": r.headers.get("Content-Length", ""),
                    "method": "HEAD"}
    except urllib.error.HTTPError as e:
        return {"ok": e.code in (200, 206), "status": e.code,
                "content_type": e.headers.get("Content-Type", "") if e.headers else "",
                "method": "HEAD", "note": str(e.reason)[:60]}
    except Exception as e:  # noqa: BLE001
        # some servers reject HEAD; try a 1 KB ranged GET before giving up
        try:
            req2 = urllib.request.Request(url, headers={"User-Agent": UA,
                                                        "Range": "bytes=0-1023"})
            with urllib.request.urlopen(req2, timeout=TIMEOUT) as r:
                return {"ok": True, "status": r.status,
                        "content_type": r.headers.get("Content-Type", ""),
                        "length": r.headers.get("Content-Length", ""),
                        "method": "GET"}
        except Exception as e2:  # noqa: BLE001
            return {"ok": False, "status": None,
                    "error": f"{type(e).__name__}: {str(e)[:60]}",
                    "error2": f"{type(e2).__name__}: {str(e2)[:60]}"}


def main():
    rows = json.loads(NORM.read_text(encoding="utf-8"))
    by_source = defaultdict(list)
    for r in rows:
        if r["non_http"] or not r["url"].startswith("http"):
            continue
        by_source[r["source"]].append(r)

    jobs = []
    for src, rs in by_source.items():
        for r in rs[:SAMPLE_PER_SOURCE]:
            jobs.append((src, r["url"]))

    print(f"probing {len(jobs)} URLs across {len(by_source)} sources "
          f"(HTTP + video formats only)")
    with ThreadPoolExecutor(max_workers=12) as ex:
        results = list(ex.map(lambda j: (j[0], j[1], probe(j[1])), jobs))

    per_source = defaultdict(list)
    for src, url, res in results:
        per_source[src].append(res)

    report = {}
    for src in sorted(by_source):
        res = per_source[src]
        alive = sum(1 for r in res if r["ok"])
        first = next((r for r in res if not r["ok"]), None)
        report[src] = {
            "instances_total": len(by_source[src]),
            "sampled": len(res),
            "alive": alive,
            "liveness_rate": round(alive / len(res), 3) if res else 0.0,
            "content_types": sorted({r.get("content_type", "") for r in res if r.get("content_type")}),
            "status_codes": sorted({str(r.get("status")) for r in res}),
            "failure": None if alive == len(res) else (
                (first.get("error2") or first.get("note") or first.get("error"))
                if first else "unknown"),
            "verdict": ("live" if alive == len(res)
                        else "partial" if alive else "dead"),
        }
        print(f"  {src:<18}{alive}/{len(res)} alive  {report[src]['verdict']:<8}"
              f" {report[src]['instances_total']:>5} instances"
              f"  {report[src]['failure'] or ''}")

    payload = {
        "sampled_per_source": SAMPLE_PER_SOURCE,
        "sources_total": len(by_source),
        "sources_live": sum(1 for v in report.values() if v["verdict"] == "live"),
        "sources_partial": sum(1 for v in report.values() if v["verdict"] == "partial"),
        "sources_dead": sum(1 for v in report.values() if v["verdict"] == "dead"),
        "instances_reachable": sum(v["instances_total"] for v in report.values()
                                   if v["verdict"] == "live"),
        "instances_partial": sum(v["instances_total"] for v in report.values()
                                 if v["verdict"] == "partial"),
        "per_source": report,
        "excluded_non_http": {
            "note": "flash .swf URLs are not probed; the format is unplayable today",
            "count": sum(1 for r in rows if r["non_http"]),
        },
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nlive={payload['sources_live']} partial={payload['sources_partial']} "
          f"dead={payload['sources_dead']}")
    print(f"instances behind live sources   : {payload['instances_reachable']}")
    print(f"instances behind partial sources: {payload['instances_partial']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
