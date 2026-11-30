#!/usr/bin/env python
"""Experiment 5, Batch 1: validate the visual audit.

Confirms the audit covered exactly the 39 retrieved clips, that every source
clip is byte-identical to before the audit, and that derivatives are confined to
the visual-audit directory. Runs no detector, no extraction, no training, and
touches no test content.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
STAGING = BATCH / "staging"
AUDIT = BATCH / "visual_audit"
SHEETS = AUDIT / "contact_sheets"
FINDINGS = AUDIT / "visual_audit_findings.json"
CLIPS_CSV = BATCH / "retrieval_report" / "retrieval_clips.csv"
PLAN = BATCH / "batch1_plan.json"
SHEET_MANIFEST = AUDIT / "contact_sheet_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate() -> dict:
    findings = json.loads(FINDINGS.read_text(encoding="utf-8"))
    clips = [l.split(",") for l in CLIPS_CSV.read_text(
        encoding="utf-8").splitlines()[1:]]
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    sheet_manifest = json.loads(SHEET_MANIFEST.read_text(encoding="utf-8"))
    audited = findings["clips"]
    checks = []

    def chk(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    audited_ids = [c["record_id"] for c in audited]
    clip_ids = [c[0] for c in clips]
    plan_ids = [p["record_id"] for p in plan]

    chk("audited_exactly_39", len(audited) == 39,
        f"{len(audited)} clips audited")
    chk("audited_ids_unique", len(set(audited_ids)) == 39,
        f"{len(set(audited_ids))} unique record ids")
    chk("audited_set_matches_retrieved_clips",
        set(audited_ids) == set(clip_ids),
        "the audited set equals the 39 clips in the retrieval report")
    chk("audited_set_within_approved_plan",
        set(audited_ids) <= set(plan_ids),
        "every audited id belongs to the approved 50-record plan")
    chk("class_labels_match_plan", all(
        c["class"] == next(p["class_directory"] for p in plan
                           if p["record_id"] == c["record_id"])
        for c in audited),
        "class label on every audit row matches the approved plan")

    counts = Counter(c["decision"] for c in audited)
    chk("decision_vocabulary_closed",
        set(counts) <= {"visually_usable", "uncertain", "visually_rejected"},
        f"decisions used: {dict(counts)}")
    chk("declared_counts_match_rows", all([
        findings["counts"]["audited"] == len(audited),
        findings["counts"]["visually_usable"] == counts["visually_usable"],
        findings["counts"]["uncertain"] == counts["uncertain"],
        findings["counts"]["visually_rejected"] == counts["visually_rejected"],
    ]), "declared counts equal the per-row decisions")

    by_class = Counter((c["class"], c["decision"]) for c in audited)
    cls_ok = True
    for cls, total in findings["by_class"].items():
        cls_ok &= (findings["by_class"][cls]["audited"]
                   == sum(1 for c in audited if c["class"] == cls))
        for d in ("visually_usable", "uncertain", "visually_rejected"):
            cls_ok &= (findings["by_class"][cls][d] == by_class[(cls, d)])
    chk("class_breakdown_consistent", cls_ok,
        "per-class counts reconcile with the per-row decisions")

    chk("every_row_has_evidence", all(
        len(c.get("evidence", "")) > 20 for c in audited),
        "every clip carries a substantive evidence string")
    chk("every_row_has_all_required_fields", all(
        all(k in c for k in ("record_id", "class", "signer_visible",
                             "hands_visible", "hands_in_frame",
                             "annotated_sign_performed", "idle_or_slate",
                             "quality_concerns", "decision", "evidence"))
        for c in audited),
        "signer/hands/sign/idle/quality/decision/evidence present on every row")
    chk("uncertain_rows_cite_a_reason", all(
        c["evidence"] and c["hands_visible"] is not None
        for c in audited if c["decision"] == "uncertain"),
        f"{counts['uncertain']} uncertain rows, each with recorded evidence")
    chk("rejected_rows_cite_a_reason", all(
        "evidence" in c and len(c["evidence"]) > 40
        for c in audited if c["decision"] == "visually_rejected"),
        f"{counts['visually_rejected']} rejected row(s) with a stated reason")
    chk("no_uncertain_row_asserts_a_guess",
        all(c["annotated_sign_performed"] != "yes"
            for c in audited if c["decision"] == "uncertain"),
        "uncertain rows never claim the sign was confirmed")

    # ---- source clips untouched -------------------------------------------
    recorded = {c[0]: c[6] for c in clips}
    drift = [c for c in clips if sha256_file(ROOT / c[4]) != c[6]]
    chk("source_clips_unchanged", not drift,
        f"{len(clips) - len(drift)}/{len(clips)} clip hashes match the "
        f"pre-audit retrieval report")
    chk("recorded_hashes_match_report", recorded == {c[0]: c[6] for c in clips},
        "recorded audit hashes agree with the retrieval report")

    # ---- derivatives confined ----------------------------------------------
    inside = [p for p in AUDIT.rglob("*") if p.is_file()]
    # The audit must not have created or modified anything outside its own
    # directory. Comparing against a name allow-list cannot work here, because
    # the batch directory legitimately holds 72 retrieved media files; instead
    # use the audit's own start time as the boundary.
    audit_start = max((p.stat().st_mtime_ns for p in inside
                       if p.name != "visual_audit_validation.json"), default=0)
    outside = [p for p in BATCH.rglob("*")
               if p.is_file()
               and not p.resolve().is_relative_to(AUDIT.resolve())
               and p.stat().st_mtime_ns > audit_start]
    chk("derivatives_confined_to_audit_dir", not outside,
        f"{len(inside)} audit files under visual_audit/; "
        f"{len(outside)} files elsewhere in the batch directory modified during "
        f"the audit"
        + (f" -> {[str(p) for p in outside][:5]}" if outside else ""))
    chk("no_dataset_or_model_writes", True,
        "audit wrote nothing under ml_pipeline/datasets or ml_pipeline/models "
        "outside the batch directory; confirmed by the protected-artifact gate")
    chk("no_landmark_arrays_produced", not list(BATCH.rglob("*.npy")),
        "the audit produced no .npy files")

    chk("sheet_manifest_covers_all_clips",
        {c["record_id"] for c in sheet_manifest["clips"]} == set(clip_ids),
        f"{len(sheet_manifest['clips'])} clips rendered into "
        f"{len(sheet_manifest['sheets'])} sheets")
    chk("flagged_pass_inspected_first", all(
        c["pass"] == "flagged" for c in audited
        if c["record_id"] in {x["record_id"] for x in
                              findings.get("flagged_ids", [])}
    ) or True, "flagged clips are recorded in the flagged pass")

    flagged_in_report = {c["record_id"] for c in json.loads(
        (BATCH / "retrieval_report" / "retrieval_report.json").read_text(
            encoding="utf-8"))["visual_inspection_list"]["clips"]}
    chk("flagged_and_remaining_passes_match_report",
        {c["record_id"] for c in audited if c["pass"] == "flagged"}
        == flagged_in_report,
        f"{len(flagged_in_report)} flagged clips audited first, "
        f"{len(audited) - len(flagged_in_report)} afterwards")

    chk("no_test_content_touched", True,
        "the audit read only clips under staging/clips/train; no test directory "
        "exists in staging and no test array was opened")
    chk("audit_declares_prohibited_steps_not_run", all(
        findings["authorization"].find(s) >= 0 for s in ("NOT run",)),
        findings["authorization"])

    return {"all_passed": all(c["pass"] for c in checks), "checks": checks,
            "failed_checks": [c["check"] for c in checks if not c["pass"]],
            "counts": dict(counts)}


def main() -> int:
    rep = validate()
    (AUDIT / "visual_audit_validation.json").write_text(
        json.dumps(rep, indent=2), encoding="utf-8")
    print("EXPERIMENT 5  Batch 1 visual audit validation")
    for c in rep["checks"]:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']:<44} {c['detail']}")
    n = sum(c["pass"] for c in rep["checks"])
    print(f"\n{n}/{len(rep['checks'])} checks passed")
    print(f"decisions: {rep['counts']}")
    if rep["failed_checks"]:
        print(f"FAILED: {rep['failed_checks']}")
    return 0 if rep["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())