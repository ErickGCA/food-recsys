#!/usr/bin/env python3
"""Validate Conventional Commits format for a message file or git commit range."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

CONVENTIONAL_RE = re.compile(
    r"^(feat|fix|docs|chore|refactor|style|test|perf|ci|build)"
    r"(\([a-z0-9._/-]+\))?!?: .+"
)


def is_valid_subject(subject: str) -> bool:
    """Return True if the commit subject matches Conventional Commits or a merge commit."""
    clean = subject.strip()
    if clean.startswith(("Merge ", "Revert ")):
        return True
    return bool(CONVENTIONAL_RE.match(clean))


def check_file(path: Path) -> int:
    text = path.read_text(encoding="utf-8")
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")),
        "",
    )
    if not is_valid_subject(first_line):
        print(
            f"[check_commit_msg] FAIL: '{first_line}' does not follow Conventional Commits "
            "(e.g. 'feat(api): add feature' or 'fix(ml): handle edge case').",
            file=sys.stderr,
        )
        return 1
    return 0


def check_range(commit_range: str) -> int:
    result = subprocess.run(
        ["git", "log", "--format=%H %s", commit_range],
        check=True,
        capture_output=True,
        text=True,
    )
    failures: list[str] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        sha, _, subject = line.partition(" ")
        if not is_valid_subject(subject):
            failures.append(f"  - {sha[:7]}: {subject}")
    if failures:
        print("[check_commit_msg] FAIL: invalid commit messages found:", file=sys.stderr)
        for item in failures:
            print(item, file=sys.stderr)
        return 1
    print(f"[check_commit_msg] OK ({commit_range})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=Path, help="Path to a commit message file.")
    group.add_argument(
        "--range", dest="commit_range", help="Git revision range (e.g. HEAD~1..HEAD)."
    )
    args = parser.parse_args()
    if args.file is not None:
        return check_file(args.file)
    return check_range(args.commit_range)


if __name__ == "__main__":
    raise SystemExit(main())
