---
name: docs-sync
description: Synchronize README.md, README.pt-BR.md, docs/milestones.md, docs/design.md, and ADRs after any backend milestone or API contract change.
---

# Documentation Sync Workflow (`food-recsys`)

Run this skill whenever an endpoint, ML benchmark, or architectural decision changes.

## Checklist

1. **API Endpoints & Quickstart:** Verify `README.md` and `README.pt-BR.md` list the exact live endpoints, env vars, and `uv` commands. Remove references to deleted routes.
2. **Experiment Log:** Append new benchmark runs to `docs/milestones.md` with dataset slice size, seed count, mean ± std, and baselines. Never mix pre-ADR-007 and post-ADR-007 numbers without explicit labels.
3. **Design Write-Up & ADRs:** Update `docs/design.md` and add a new numbered ADR under `docs/adr/` for any structural decision.
4. **Style & Links:** Verify every relative markdown link resolves, Mermaid blocks use supported types (`flowchart`, `sequenceDiagram`), and no em-dashes (`—`) or en-dashes (`–`) appear in prose.
5. **Quality Gates:** Run `uv run ruff check .` and `git diff --stat` to confirm only intended docs changed.
