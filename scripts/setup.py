"""Local development setup entry point.

Dependencies are declared in ``requirements.txt``; install them with
``python -m pip install -r requirements.txt``.
"""

from pathlib import Path


def main() -> None:
    print(f"Project root: {Path(__file__).resolve().parents[1]}")
    print("Install dependencies with: python -m pip install -r requirements.txt")


if __name__ == "__main__":
    main()
