"""Small, dependency-free helper functions reused across the app."""
from __future__ import annotations

import os
import shutil
import subprocess


def ensure_dir(path: str) -> str:
    """Create *path* (if missing) and return it."""
    os.makedirs(path, exist_ok=True)
    return path


def safe_remove(path: str) -> None:
    """Remove a file or directory tree, ignoring errors."""
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def truncate(text: str, width: int = 60) -> str:
    """Truncate *text* to *width* characters, appending ``…`` if cut."""
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def label_to_filename(label: str) -> str:
    """Make a string safe for use as a filename."""
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in label)
    return safe


def which(cmd: str) -> str | None:
    """Return the full path to *cmd* or *None* if not found."""
    return shutil.which(cmd)


def run_command(cmd: list[str]) -> tuple[int, str, str]:
    """Run *cmd* and return (returncode, stdout, stderr)."""
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr
