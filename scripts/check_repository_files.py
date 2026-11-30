"""Read-only pre-push filename/size check; does not stage or publish files."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    output = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT)
    paths = sorted(set(p for p in output.decode("utf-8").split("\0") if p))
    issues = []
    for relative in paths:
        p = ROOT / relative
        if not p.is_file():
            continue
        name = p.name.lower()
        if name == ".env" or (name.startswith(".env.") and name != ".env.example") or p.suffix.lower() in {".pem", ".key", ".p12"}:
            issues.append((relative, "possible credential file"))
        if p.suffix.lower() in {".npy", ".npz", ".parquet", ".mp4", ".avi", ".keras", ".h5", ".sqlite"}:
            issues.append((relative, "local dataset/model/database artifact"))
        if p.stat().st_size > 50 * 1024 * 1024:
            issues.append((relative, "larger than 50 MiB"))
    for path, reason in issues:
        print(f"REVIEW {path}: {reason}")
    print(f"Checked {len(paths)} candidate files; {len(issues)} items need review. No files changed.")
    return 1 if issues else 0

if __name__ == "__main__":
    raise SystemExit(main())
