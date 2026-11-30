"""Resolve whether an Experiment 5 tool is authorised to act.

Extracted after the same defect appeared twice: a ``--dry-run`` argument declared
with ``default=True`` makes ``args.execute and not args.dry_run`` permanently
false, so an authorised run silently does nothing and reports a clean dry-run
success.

The rule is now stated once, here, and both the fetcher and the extractor call
it:

* **dry run is the default**, and is the only mode reachable without an explicit
  ``--execute``;
* ``--execute`` alone authorises the run;
* ``--execute --dry-run`` forces dry run, so an explicit dry-run check always
  wins.
"""
from __future__ import annotations

import argparse


def resolve_execute(argv=None) -> tuple[bool, argparse.Namespace]:
    """Return ``(execute, namespace)`` for the given argv."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--dry-run", action="store_true", default=False)
    args, _ = ap.parse_known_args(argv)
    return bool(args.execute and not args.dry_run), args


def add_execute_arguments(ap: argparse.ArgumentParser, noun: str) -> None:
    """Register the standard ``--execute`` / ``--dry-run`` pair."""
    ap.add_argument("--execute", action="store_true",
                    help=f"actually {noun} (requires explicit authorisation)")
    ap.add_argument("--dry-run", action="store_true", default=False,
                    help="force dry run even if --execute is present; the default")