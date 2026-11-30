"""Verify local presentation assets without loading or modifying models."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT / "docs/runtime_assets.json").read_text())
    failed = []
    for relative, expected in manifest["assets"].items():
        path = ROOT / relative
        if not path.is_file():
            failed.append(f"Missing: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            failed.append(f"Hash mismatch: {relative}")
    for issue in failed:
        print(issue)
    print(f"{len(manifest['assets']) - len(failed)}/{len(manifest['assets'])} assets match the presentation snapshot.")
    return 1 if failed else 0

if __name__ == "__main__":
    raise SystemExit(main())
