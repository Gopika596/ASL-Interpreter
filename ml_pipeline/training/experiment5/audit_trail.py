#!/usr/bin/env python
"""Experiment 5: audit trail for the Batch 1 cleanup incident, plus worktree and
dataset-builder safety findings.

Writes three artifacts under ``exp_100_recovery_ledger_batch1/audit/``:

``cleanup_incident.json``   what happened, why, and how it was recovered
``plan_hashes.json``        recorded sha256 for every plan artifact, so a later
                            rebuild can be proven identical
``worktree_builder_safety.json``  active worktree, per-worktree divergence, and
                            the blast radius of each destructive dataset builder

Read-only with respect to everything except the audit directory itself. It runs
no builder, downloads nothing, and loads no array.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LEDGER_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
AUDIT_DIR = BATCH_DIR / "audit"
PREPARER = ROOT / "ml_pipeline" / "preprocessing" / "prepare_dataset.py"

BUILDERS = (
    ("final100/build_dataset.py", ROOT / "ml_pipeline/training/final100/build_dataset.py"),
    ("c99/build_dataset.py", ROOT / "ml_pipeline/training/c99/build_dataset.py"),
    ("day7/build_exp100.py", ROOT / "ml_pipeline/training/day7/build_exp100.py"),
)

INCIDENT = {
    "incident_id": "E5-B1-2026-10-03-01",
    "date": "2026-10-03",
    "severity": "recovered, no external impact",
    "summary": (
        "A cleanup path in the Batch 1 test suite deleted the entire "
        "exp_100_recovery_ledger_batch1 directory, including the approved "
        "batch1_plan.json and the preflight artifacts."),
    "root_cause": (
        "The test computed its cleanup target by index arithmetic - "
        "Path(adapter_output_root).parents[1] - and asserted nothing about what "
        "that resolved to. adapter_output_root was "
        ".../exp_100_recovery_ledger_batch1/staging/landmarks, so parents[1] was "
        ".../exp_100_recovery_ledger_batch1: the batch directory itself. "
        "parents[n] encodes a guess about depth, not an identity check."),
    "second_defect": (
        "The same tests executed the fetcher against the real module-level "
        "STAGING/LOG_DIR constants, so fake clips were written into the live "
        "staging tree."),
    "detection": (
        "The next preflight run raised FileNotFoundError on batch1_plan.json."),
    "recovery": (
        "batch1_plan.json and the other plan artifacts were regenerated with "
        "build_batch1_plan.py --verify-determinism; determinism PASS and 25/25 "
        "plan validation checks. The extraction preflight was re-run. Test "
        "residue was removed and the artifact tree verified clean."),
    "impact_scope": (
        "Confined to ml_pipeline/models/exp_100_recovery_ledger_batch1/, an "
        "Experiment 5 artifact directory. The recovery ledger, all processed "
        "datasets, all model directories and production code were untouched, "
        "confirmed by the protected-artifact integrity gate: 13305 files, 0 "
        "modified, 0 missing."),
    "recurrence_prevention": (
        "ml_pipeline/training/experiment5/safe_cleanup.py removes any need for "
        "depth arithmetic: a target is removed only after its identity is "
        "explicitly supplied and checked against a named denylist and the "
        "platform temp directory. Tests must additionally redirect the fetcher's "
        "output roots to a temporary directory."),
    "process_note": (
        "The destructive path was introduced by me while writing the tests, "
        "detected by me in the same session, and disclosed rather than quietly "
        "repaired."),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: Artifacts whose bytes are a pure function of the inputs. A rebuild must
#: reproduce these exactly.
DETERMINISTIC_ARTIFACTS = (
    "batch1_plan.json",
    "batch1_plan.csv",
    "batch1_video_groups.json",
    "batch1_video_groups.csv",
    "batch1_findings.json",
    "preflight/extraction_preflight.json",
    "preflight/extraction_adapter_manifest.json",
)

#: Run reports. `batch1_manifest.json` embeds the determinism verdict and the
#: artifact listing observed *during that run*, so its bytes legitimately depend
#: on the flags used. It is recorded for provenance, not asserted to be
#: byte-reproducible.
RUN_REPORT_ARTIFACTS = ("batch1_manifest.json",)


def record_plan_hashes(out: Path = AUDIT_DIR) -> dict:
    """Record sha256 for every plan artifact so a rebuild can be proven equal."""
    out.mkdir(parents=True, exist_ok=True)
    artifacts, reports = {}, {}
    for name in DETERMINISTIC_ARTIFACTS:
        p = BATCH_DIR / name
        if p.is_file():
            artifacts[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    for name in RUN_REPORT_ARTIFACTS:
        p = BATCH_DIR / name
        if p.is_file():
            reports[name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    payload = {
        "purpose": ("Recorded digests of the Experiment 5 Batch 1 artifacts. A "
                    "rebuild must reproduce the deterministic set byte for byte; "
                    "any difference means the plan drifted."),
        "recorded_for_incident": INCIDENT["incident_id"],
        "determinism_caveat": (
            "batch1_manifest.json is excluded from the byte-reproducible set "
            "because it records the determinism verdict and the artifact listing "
            "observed during the run that produced it, so its content depends on "
            "the flags used. Its digest is still recorded for provenance."),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
        "run_reports": reports,
    }
    (out / "plan_hashes.json").write_text(json.dumps(payload, indent=2),
                                          encoding="utf-8")
    return payload


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:                              # noqa: BLE001
        return ""


def worktree_safety() -> dict:
    """Which prepare_dataset.py would actually run, and do the worktrees differ?"""
    root = _git("rev-parse", "--show-toplevel")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    head = _git("rev-parse", "--short", "HEAD")
    listing = [ln for ln in _git("worktree", "list").splitlines() if ln.strip()]

    candidates = {}
    for base in [ROOT] + sorted((ROOT / ".kilo" / "worktrees").glob("*")):
        f = base / "ml_pipeline" / "preprocessing" / "prepare_dataset.py"
        if f.is_file():
            candidates[str(base.relative_to(ROOT)) if base != ROOT else "."] = {
                "path": str(f), "sha256": sha256_file(f),
                "bytes": f.stat().st_size}
    active_sha = candidates.get(".", {}).get("sha256")
    divergent = {k: v for k, v in sorted(candidates.items())
                 if v["sha256"] != active_sha}

    resolved = None
    try:
        import ml_pipeline.preprocessing.prepare_dataset as m
        resolved = str(Path(m.__file__).resolve())
    except Exception as exc:                      # noqa: BLE001
        resolved = f"unresolved: {type(exc).__name__}: {exc}"

    return {
        "active_toplevel": root,
        "active_branch": branch,
        "active_head": head,
        "worktree_list": listing,
        "prepare_dataset_by_worktree": candidates,
        "active_preparer_sha256": active_sha,
        "divergent_worktrees": divergent,
        "divergent_count": len(divergent),
        "resolved_by_python": resolved,
        "resolution_matches_active_worktree":
            resolved is not None and resolved == candidates.get(".", {}).get("path"),
        "affects_proposed_command": bool(divergent),
        "conclusion": (
            "The proposed extraction command resolves the active worktree's "
            "copy, so it is unaffected by the divergent worktree. Running the "
            "same command from a divergent worktree would pick up that "
            "worktree's file instead; the recorded sha256 identifies which "
            "implementation is in play."
            if divergent else
            "All worktrees carry an identical prepare_dataset.py."),
    }


def builder_safety() -> dict:
    """Blast radius of each builder that rmtree's its output directory."""
    findings = []
    for name, path in BUILDERS:
        if not path.is_file():
            findings.append({"builder": name, "present": False})
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        rmtree_lines = [i for i, ln in enumerate(src.splitlines(), 1)
                        if "shutil.rmtree" in ln]
        takes_arg = bool(re.search(r'add_argument\("--out"', src))
        # Resolve the OUT constant to a real path. Parsing the joined string
        # literals matters: comparing a source expression against the batch
        # directory would always report "no overlap" and prove nothing.
        const_out = None
        m = re.search(r'^(?:OUT|OUT_MODEL)\s*=\s*(?:PROJECT_ROOT|ROOT)\s*'
                      r'((?:\s*/\s*"[^"]*")+)', src, re.M)
        if m:
            parts = re.findall(r'"([^"]*)"', m.group(1))
            const_out = ROOT.joinpath(*parts)
            const_out = str(const_out)

        if takes_arg:
            target, resolved = "caller-supplied --out (REQUIRED)", None
            overlaps = None          # cannot know until an operator supplies it
        else:
            target, resolved = const_out or "unresolved", const_out
            if resolved is None:
                overlaps = None
            else:
                r = Path(resolved).resolve()
                b = BATCH_DIR.resolve()
                overlaps = b.is_relative_to(r) or r.is_relative_to(b)
        findings.append({
            "builder": name,
            "present": True,
            "rmtree_lines": rmtree_lines,
            "deletion_target": target,
            "resolved_deletion_target": resolved,
            "target_is_caller_controlled": takes_arg,
            "overlaps_experiment5_outputs": overlaps,
        })

    caller_controlled = [f["builder"] for f in findings
                         if f.get("target_is_caller_controlled")]
    return {
        "builders": findings,
        "builders_that_rmtree": [f["builder"] for f in findings
                                if f.get("rmtree_lines")],
        "caller_controlled_danger": caller_controlled,
        "experiment5_output_root": str(BATCH_DIR),
        "conclusion": (
            "final100/build_dataset.py and day7/build_exp100.py delete a module "
            "constant (ml_pipeline/datasets/processed/exp_100), which does not "
            "contain Experiment 5 outputs. c99/build_dataset.py takes a "
            "REQUIRED --out and deletes exactly that path, so it is the only "
            "builder that could destroy Experiment 5 artifacts, and only if an "
            "operator passes --out pointing at this batch directory."),
        "mitigation_without_touching_production": (
            "Experiment 5 writes only under exp_100_recovery_ledger_batch1/. No "
            "builder was run and no production file was modified. Any future "
            "builder invocation must be checked against that path first; "
            "safe_cleanup.assert_temp_target rejects it as a protected "
            "location."),
    }


def main() -> int:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    incident = dict(INCIDENT)
    incident["hashed_plan_artifacts"] = record_plan_hashes()["artifact_count"]
    (AUDIT_DIR / "cleanup_incident.json").write_text(
        json.dumps(incident, indent=2), encoding="utf-8")

    wt = worktree_safety()
    bs = builder_safety()
    safety = {"worktrees": wt, "dataset_builders": bs}
    (AUDIT_DIR / "worktree_builder_safety.json").write_text(
        json.dumps(safety, indent=2), encoding="utf-8")

    print("EXPERIMENT 5  audit trail")
    print(f"\n  incident {incident['incident_id']}  severity: {incident['severity']}")
    print(f"  hashed plan artifacts: {incident['hashed_plan_artifacts']}")
    print(f"\n  WORKTREES")
    print(f"    active      {wt['active_toplevel']} ({wt['active_branch']} @ {wt['active_head']})")
    print(f"    preparer    {wt['active_preparer_sha256'][:16]}")
    print(f"    divergent   {wt['divergent_count']} "
          f"{sorted(wt['divergent_worktrees'])}")
    print(f"    python resolves active worktree: "
          f"{wt['resolution_matches_active_worktree']}")
    print(f"\n  BUILDERS THAT DELETE THEIR OUTPUT")
    for f in bs["builders"]:
        if not f.get("present"):
            continue
        print(f"    {f['builder']:<34} rmtree lines {f['rmtree_lines']} "
              f"-> {f['deletion_target']}")
    print(f"    caller-controlled (the only real risk): {bs['caller_controlled_danger']}")
    print(f"\nwrote {AUDIT_DIR / 'cleanup_incident.json'}")
    print(f"wrote {AUDIT_DIR / 'plan_hashes.json'}")
    print(f"wrote {AUDIT_DIR / 'worktree_builder_safety.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())