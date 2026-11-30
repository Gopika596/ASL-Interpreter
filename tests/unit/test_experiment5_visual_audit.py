"""Experiment 5 Batch 1 visual audit: validation tests.

The audit's value depends on three things being checkable: it covered exactly the
retrieved clips, it did not touch them, and it does not overstate what a visual
pass proves. These tests assert all three.
"""
import hashlib
import json
from pathlib import Path

import pytest

from ml_pipeline.training.experiment5 import validate_visual_audit as va

REPO = Path(__file__).resolve().parents[2]
BATCH = REPO / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
AUDIT = BATCH / "visual_audit"
FINDINGS = AUDIT / "visual_audit_findings.json"
VALIDATION = AUDIT / "visual_audit_validation.json"
CLIPS_CSV = BATCH / "retrieval_report" / "retrieval_clips.csv"
REPORT = BATCH / "retrieval_report" / "retrieval_report.json"
SHEETS = AUDIT / "contact_sheets"
PRESENT = FINDINGS.is_file() and CLIPS_CSV.is_file()

DECISIONS = {"visually_usable", "uncertain", "visually_rejected"}
needs_audit = pytest.mark.skipif(not PRESENT, reason="visual audit not present")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


@pytest.fixture(scope="module")
def findings():
    return json.loads(FINDINGS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def clips():
    return [l.split(",") for l in CLIPS_CSV.read_text(encoding="utf-8").splitlines()[1:]]


@needs_audit
class TestCoverage:
    def test_validator_reports_all_checks_passing(self):
        rep = json.loads(VALIDATION.read_text(encoding="utf-8"))
        assert rep["failed_checks"] == []
        assert rep["all_passed"] is True

    def test_exactly_39_clips_audited(self, findings):
        assert len(findings["clips"]) == 39
        assert findings["counts"]["audited"] == 39

    def test_audited_ids_are_unique(self, findings):
        ids = [c["record_id"] for c in findings["clips"]]
        assert len(set(ids)) == 39

    def test_audited_set_equals_retrieved_set(self, findings, clips):
        assert {c["record_id"] for c in findings["clips"]} == {c[0] for c in clips}

    def test_class_labels_match_the_approved_plan(self, findings):
        plan = json.loads((BATCH / "batch1_plan.json").read_text(encoding="utf-8"))
        want = {p["record_id"]: p["class_directory"] for p in plan}
        assert all(c["class"] == want[c["record_id"]] for c in findings["clips"])

    def test_flagged_clips_were_audited_in_the_flagged_pass(self, findings):
        flagged = {c["record_id"] for c in json.loads(
            REPORT.read_text(encoding="utf-8"))["visual_inspection_list"]["clips"]}
        rows = findings["clips"]
        assert all(c["pass"] == "flagged" for c in rows
                   if c["record_id"] in flagged)
        assert all(c["pass"] == "remaining" for c in rows
                   if c["record_id"] not in flagged)
        assert sum(1 for c in rows if c["pass"] == "flagged") == len(flagged) == 16


@needs_audit
class TestDecisions:
    def test_decision_vocabulary_is_closed(self, findings):
        assert {c["decision"] for c in findings["clips"]} <= DECISIONS

    def test_declared_counts_match_the_rows(self, findings):
        from collections import Counter
        n = Counter(c["decision"] for c in findings["clips"])
        assert findings["counts"]["visually_usable"] == n["visually_usable"]
        assert findings["counts"]["uncertain"] == n["uncertain"]
        assert findings["counts"]["visually_rejected"] == n["visually_rejected"]

    def test_per_class_breakdown_reconciles(self, findings):
        from collections import Counter
        for cls, declared in findings["by_class"].items():
            rows = [c for c in findings["clips"] if c["class"] == cls]
            assert declared["audited"] == len(rows), cls
            n = Counter(r["decision"] for r in rows)
            assert declared["visually_usable"] == n["visually_usable"], cls
            assert declared["uncertain"] == n["uncertain"], cls
            assert declared["visually_rejected"] == n["visually_rejected"], cls

    def test_totals_reconcile_across_classes(self, findings):
        for field in ("visually_usable", "uncertain", "visually_rejected"):
            per_class = sum(v[field] for v in findings["by_class"].values())
            assert per_class == findings["counts"][field], field

    def test_every_row_has_evidence_and_required_fields(self, findings):
        required = ("record_id", "class", "signer_visible", "hands_visible",
                    "hands_in_frame", "annotated_sign_performed", "idle_or_slate",
                    "quality_concerns", "decision", "evidence")
        for c in findings["clips"]:
            assert all(k in c for k in required), c["record_id"]
            assert len(c["evidence"]) > 20, c["record_id"]

    def test_uncertain_rows_never_assert_the_sign(self, findings):
        for c in findings["clips"]:
            if c["decision"] == "uncertain":
                assert c["annotated_sign_performed"] != "yes", c["record_id"]
                assert c["evidence"]

    def test_rejected_rows_state_a_reason(self, findings):
        for c in findings["clips"]:
            if c["decision"] == "visually_rejected":
                assert len(c["evidence"]) > 40, c["record_id"]

    def test_audit_does_not_claim_detection_or_training_suitability(self,
                                                                    findings):
        text = " ".join(findings["caveats"]).lower()
        assert "does not imply mediapipe" in text
        assert "not independently confirmed" in text
        assert "cannot establish" in text


@needs_audit
class TestSourceIntegrity:
    def test_all_39_source_clips_are_byte_identical(self, clips):
        drift = [c[0] for c in clips if sha256_file(REPO / c[4]) != c[6]]
        assert drift == [], f"clips modified during the audit: {drift}"

    def test_no_source_clip_was_renamed_or_removed(self, clips):
        for c in clips:
            assert (REPO / c[4]).is_file(), c[0]

    def test_clip_count_is_still_39(self):
        assert len(list((BATCH / "staging" / "clips").rglob("*.mp4"))) == 39

    def test_audit_produced_no_arrays(self):
        """Scoped to the audit directory.

        Landmark extraction was authorised in a later milestone and legitimately
        wrote arrays to staging/landmarks; the audit itself must still hold no
        array, which is the invariant that can survive later steps.
        """
        assert not list(AUDIT.rglob("*.npy"))

    def test_no_audit_derivative_escapes_the_audit_dir(self):
        """The original mtime-boundary form of this check is no longer
        measurable: later authorised milestones legitimately wrote to the batch
        directory. The durable invariant is that every derivative the audit
        declares lives inside the audit directory, and that the source clips it
        read are still byte-identical.
        """
        manifest = json.loads(
            (AUDIT / "contact_sheet_manifest.json").read_text(encoding="utf-8"))
        for name in {s["name"] for s in manifest["sheets"]}:
            p = AUDIT / "contact_sheets" / name
            assert p.is_file(), name
            assert p.resolve().is_relative_to(AUDIT.resolve()), name
        for name in ("contact_sheet_manifest.json", "visual_audit_findings.json",
                     "visual_audit_validation.json"):
            p = AUDIT / name
            assert p.is_file(), name
            assert p.resolve().is_relative_to(AUDIT.resolve()), name
        assert all(p.suffix in (".jpg", ".json") for p in AUDIT.rglob("*")
                   if p.is_file()), "unexpected derivative type in the audit dir"

    def test_source_clips_read_by_the_audit_are_still_identical(self, clips):
        drift = [c[0] for c in clips if sha256_file(REPO / c[4]) != c[6]]
        assert drift == [], f"source clips changed since the audit: {drift}"


@needs_audit
class TestDerivatives:
    def test_contact_sheets_exist_for_every_clip(self):
        manifest = json.loads(
            (AUDIT / "contact_sheet_manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["clips"]) == 39
        assert {c["record_id"] for c in manifest["clips"]} == \
            {c["record_id"] for c in json.loads(
                FINDINGS.read_text(encoding="utf-8"))["clips"]}

    def test_every_sheet_file_is_present_and_non_empty(self):
        manifest = json.loads(
            (AUDIT / "contact_sheet_manifest.json").read_text(encoding="utf-8"))
        for s in manifest["sheets"]:
            p = SHEETS / s["name"]
            assert p.is_file() and p.stat().st_size > 0, s["name"]
            assert p.stat().st_size == s["bytes"], s["name"]

    def test_sheets_record_the_sampling_strategy(self):
        manifest = json.loads(
            (AUDIT / "contact_sheet_manifest.json").read_text(encoding="utf-8"))
        s = manifest["sampling"]
        assert s["frames_per_clip"] >= 4
        assert "evenly spaced" in s["strategy"]
        assert "full clip" in s["strategy"]

    def test_all_derivatives_live_under_the_audit_directory(self):
        for p in AUDIT.rglob("*"):
            if p.is_file():
                assert p.resolve().is_relative_to(AUDIT.resolve())

    def test_no_derivative_lands_in_a_dataset_or_model_root(self):
        """Derivatives stay inside the audit directory.

        The audit directory itself lives under ``ml_pipeline/models``, so the
        check is that no JPEG exists anywhere else in the data or model trees.
        """
        for root in (REPO / "ml_pipeline" / "datasets",
                     REPO / "ml_pipeline" / "models"):
            stray = [p for p in root.rglob("*.jpg")
                     if not p.resolve().is_relative_to(AUDIT.resolve())]
            assert stray == [], [str(p) for p in stray]


@needs_audit
class TestValidatorIsSelfConsistent:
    def test_validator_recomputes_the_same_counts(self):
        rep = json.loads(VALIDATION.read_text(encoding="utf-8"))
        findings = json.loads(FINDINGS.read_text(encoding="utf-8"))
        assert rep["counts"]["visually_usable"] == \
            findings["counts"]["visually_usable"]
        assert rep["counts"]["uncertain"] == findings["counts"]["uncertain"]
        assert rep["counts"]["visually_rejected"] == \
            findings["counts"]["visually_rejected"]

    def test_validator_has_no_unverified_checks(self):
        rep = json.loads(VALIDATION.read_text(encoding="utf-8"))
        assert all(isinstance(c["pass"], bool) for c in rep["checks"])

    def test_validator_declares_prohibited_steps_not_run(self, findings):
        auth = findings["authorization"]
        for phrase in ("MediaPipe", "landmark extraction", "dataset builders",
                       "training"):
            assert phrase in auth, phrase
        assert "NOT run" in auth
        assert "No test-set content" in auth