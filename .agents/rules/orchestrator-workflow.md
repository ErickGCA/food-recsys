# Orchestrator Workflow: Planner vs. Executor

Follow this workflow to minimize token waste, keep changes focused, and enforce strict review discipline across multi-step tasks.

## 1. Planner vs. Executor Separation

- **Planner:**
  - Read only what is necessary to decide.
  - Write a concise, exact plan: target files, content outline, tests, and atomic commits.
  - Review every Executor diff against the Acceptance Criteria before closing a phase.
  - Implement directly (instead of delegating) when a subtle mistake is costly: architectural or layering refactors, concurrency or batching logic, CI/gate scripts, or ML anti-leakage code.
- **Executor:**
  - Implement the exact plan with no extra scope or unrequested refactors.
  - Run repository quality gates after every change.
  - Commit atomically using Conventional Commits, staging files by explicit path (`git add <file>`).

## 2. Branch and Pull Request Workflow

- For multi-phase work, use one branch per phase created from an up-to-date `main`.
- Never force-push or self-merge pull requests; the maintainer reviews and merges.

## 3. Stop Conditions (Avoid Wasted Token Loops)

Stop immediately and report when any of the following occurs:

1. Requirements conflict with existing repository code in a way that changes what should be built.
2. A quality gate still fails after two honest attempts to fix the root cause.
3. A step would delete data, rewrite git history, or modify files outside the workspace.

## 4. Skip, Do Not Guess

Leave maintainer-owned decisions untouched unless explicitly instructed:

- Repository `LICENSE` selection
- Repository renames or GitHub organization settings
- Branch protection rules
- README screenshots or media captures
