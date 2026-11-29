#!/usr/bin/env bash
set -euo pipefail

chmod +x scripts/hooks/commit-msg scripts/hooks/pre-commit scripts/hooks/pre-push
chmod +x scripts/check_commit_msg.py scripts/check_test_presence.py
git config core.hooksPath scripts/hooks
echo "Installed repository Git hooks (core.hooksPath=scripts/hooks)."
