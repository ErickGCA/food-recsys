---
name: cold-review
description: Run an independent cold code review of a branch diff using a read-only subagent with no prior implementation context.
---

# Cold Review Workflow (`food-recsys`)

Use this skill before merging or pushing significant changes to catch subtle regressions, boundary violations, or missing tests with fresh eyes.

## Steps

1. Generate the exact diff against `main` (or the base commit):
   ```bash
   git diff main...HEAD --stat
   git diff main...HEAD
   ```
2. Invoke a read-only `research` subagent and pass ONLY:
   - The diff (or changed file paths)
   - `AGENTS.md` and relevant `.agents/rules/*.md`
   - Do **not** pass your implementation rationale or chat history.
3. Ask the reviewer subagent to audit strictly for:
   - **Hexagonal boundaries:** `domain` imports nothing external; `application` depends only on `domain.ports`; `api` contains no business/ML logic.
   - **ML anti-leakage (ADR 007):** No full-dataset aggregates, no in-sample Stage-2 training, deterministic seeds.
   - **Reliability & concurrency:** Idempotency, row locks, graceful Redis fallback (`RedisError` never causes HTTP 500), batch lookups instead of N+1 loops.
   - **Test coverage & TDD:** Every `fix` has a regression test; every `feat` covers its Acceptance Criteria.
4. Address all blocking findings before committing or pushing.
