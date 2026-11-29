#!/usr/bin/env python3
"""Enforce that feat/fix changes touching src/ also update or add tests under tests/."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

TYPE_RE = re.compile(r"^(?P<ctype>[a-z]+)(\([^)]+\))?!?:")
SKIP_FOOTER_RE = re.compile(r"^Skip-Test-Check:\s*(?P<reason>.+)$", re.IGNORECASE | re.MULTILINE)
REQUIRED_TYPES = {"feat", "fix"}
MIN_REASON_LEN = 10


def _extract_type(message: str) -> str:
    first_line = next(
        (
            line.strip()
            for line in message.splitlines()
            if line.strip() and not line.startswith("#")
        ),
        "",
    )
    match = TYPE_RE.match(first_line)
    return match.group("ctype") if match else ""


def _extract_escape_reason(message: str) -> str | None:
    env_reason = os.getenv("SKIP_TEST_CHECK_REASON", "").strip()
    if env_reason:
        return env_reason
    match = SKIP_FOOTER_RE.search(message)
    if match:
        return match.group("reason").strip()
    return None


def _evaluate_commit(label: str, message: str, changed_files: list[str]) -> int:
    ctype = _extract_type(message)
    if ctype not in REQUIRED_TYPES:
        return 0

    touches_src = any(f.startswith("src/") and f.endswith(".py") for f in changed_files)
    touches_tests = any(f.startswith("tests/") and f.endswith(".py") for f in changed_files)

    if not touches_src or touches_tests:
        return 0

    reason = _extract_escape_reason(message)
    if reason is not None:
        if len(reason) < MIN_REASON_LEN:
            print(
                f"[check_test_presence] FAIL ({label}): escape-hatch reason is too short "
                f"(min {MIN_REASON_LEN} chars).",
                file=sys.stderr,
            )
            return 1
        print(f"[check_test_presence] BYPASSED ({label}) with reason: {reason}")
        return 0

    print(
        f"[check_test_presence] FAIL ({label}): '{ctype}' change modifies src/ Python files "
        "without modifying any file under tests/.\n"
        "Add a regression/acceptance test under tests/, or provide an explicit reason via "
        "SKIP_TEST_CHECK_REASON or a 'Skip-Test-Check: <reason>' commit footer.",
        file=sys.stderr,
    )
    return 1


def check_staged(message_file: Path) -> int:
    message = message_file.read_text(encoding="utf-8")
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return _evaluate_commit("staged", message, files)


def check_range(commit_range: str) -> int:
    rev_list = subprocess.run(
        ["git", "rev-list", commit_range],
        check=True,
        capture_output=True,
        text=True,
    )
    rc = 0
    for sha in [line.strip() for line in rev_list.stdout.splitlines() if line.strip()]:
        msg = subprocess.run(
            ["git", "log", "-1", "--format=%B", sha],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        files_out = subprocess.run(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", sha],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        files = [line.strip() for line in files_out.splitlines() if line.strip()]
        if _evaluate_commit(sha[:7], msg, files) != 0:
            rc = 1
    if rc == 0:
        print(f"[check_test_presence] OK ({commit_range})")
    return rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="Inspect currently staged files.")
    parser.add_argument("--message-file", type=Path, help="Commit message file (with --staged).")
    parser.add_argument("--range", dest="commit_range", help="Git revision range to inspect.")
    args = parser.parse_args()

    if args.staged:
        if args.message_file is None:
            parser.error("--message-file is required with --staged")
        return check_staged(args.message_file)
    if args.commit_range:
        return check_range(args.commit_range)
    parser.error("Provide either --staged --message-file or --range")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
