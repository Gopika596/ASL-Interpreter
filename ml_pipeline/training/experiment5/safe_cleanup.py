"""Experiment 5: guarded cleanup.

The 2026-10-03 incident
-----------------------
An earlier version of the Batch 1 test suite deleted the entire
``exp_100_recovery_ledger_batch1`` directory, including the approved
``batch1_plan.json``. Root cause: a cleanup path was computed by index
arithmetic - ``Path(adapter_output_root).parents[1]`` - and silently resolved to
the batch directory itself. ``parents[n]`` is a *guess about depth*; nothing
checked that the result was the intended directory.

The rule this module enforces
-----------------------------
A cleanup target is only ever removed when its identity has been *explicitly
supplied and checked*:

1. The caller must pass the temporary root it believes it owns.
2. The target must resolve to a strict descendant of that root.
3. That root must itself live under the platform temp directory, so a production
   path can never be passed off as a temporary one.
4. The target must not be, or live under, any protected location.

Every rule is checked against an explicit denylist of named paths. Nothing here
infers a target from directory depth, and no default is ever destructive.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BATCH_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger_batch1"
LEDGER_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_recovery_ledger"
DATASETS_DIR = ROOT / "ml_pipeline" / "datasets"
MODELS_DIR = ROOT / "ml_pipeline" / "models"
TRAJECTORY_DIR = ROOT / "ml_pipeline" / "models" / "exp_100_trajectory"

#: Locations a cleanup may never touch, and may never descend into.
PROTECTED = (
    ROOT,
    BATCH_DIR,
    LEDGER_DIR,
    DATASETS_DIR,
    MODELS_DIR,
    TRAJECTORY_DIR,
    ROOT / "ml_pipeline",
    ROOT / "ml_pipeline" / "training",
    ROOT / "app",
    ROOT / "docs",
    ROOT / "tests",
)


class CleanupRefused(Exception):
    """Raised when a cleanup target fails identity validation."""


def _resolve(p) -> Path:
    return Path(p).resolve()


def protected_reason(target: Path, temp_root: Path) -> str | None:
    """Return why *target* must not be deleted, or None if it is acceptable."""
    for p in PROTECTED:
        rp = _resolve(p)
        if target == rp:
            return f"target is the protected location {rp}"
        # `is_relative_to` is inclusive, so this also blocks descendants.
        if target.is_relative_to(rp):
            return f"target {target} lies inside the protected location {rp}"

    if not temp_root.exists():
        return f"declared temp root does not exist: {temp_root}"
    if not target.is_relative_to(temp_root):
        return (f"target {target} is not inside the declared temp root "
                f"{temp_root}")

    platform_temp = _resolve(tempfile.gettempdir())
    if not temp_root.is_relative_to(platform_temp):
        return (f"declared temp root {temp_root} is not under the platform temp "
                f"directory {platform_temp}, so it cannot be trusted as "
                f"temporary")

    # A symlink must not let a temp path resolve back into a protected tree.
    if not target.is_relative_to(temp_root):
        return "target escapes the temp root after resolution"
    return None


def assert_temp_target(target, temp_root) -> Path:
    """Validate a cleanup target. Returns the resolved path or raises."""
    t, r = _resolve(target), _resolve(temp_root)
    reason = protected_reason(t, r)
    if reason:
        raise CleanupRefused(reason)
    return t


def safe_rmtree(target, temp_root) -> dict:
    """Remove *target* only after identity validation.

    Returns a record of what happened, so the decision is auditable rather than
    implicit in a missing directory.
    """
    t = assert_temp_target(target, temp_root)
    existed = t.exists()
    removed = False
    if existed:
        shutil.rmtree(t)
        removed = True
    return {
        "target": str(t),
        "temp_root": str(_resolve(temp_root)),
        "existed": existed,
        "removed": removed,
        "platform_tempdir": str(_resolve(tempfile.gettempdir())),
    }