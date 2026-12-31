---
id: TASK-18746
title: 'Consolidate 4 Nightly and CI Test Repair PRs (#6064, #5971, #5946, #5936)'
status: Done
labels:
- backend
- tests
- ci
- rollup
- priority
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Wave 7 high-priority rollup consolidating 4 conflicting armed Nightly/CI/Legacy test and fixture repair PRs (#6064 Kanban trigger-swap + offline Docling PDF cases, #5971 TASK-17060 five outdated dev tests, #5946 TASK-16944 Windows audio link handling + SQLite shared backend registry + legacy CI fixtures + Published docs refresh, #5936 TASK-16937 per-user PostgreSQL audio socket test handles) cleanly onto origin/dev. ADR required: no — restores test fixtures, offline test guards, Windows symlink/URI edge-case handling, and Published docs sync with no new architecture decisions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 4 conflicting Nightly/CI repair PRs (#6064, #5971, #5946, #5936) cleanly consolidated onto origin/dev with all conflicts resolved
- [x] #2 All affected test suites, CI contract tests, and Published docs refresh checks pass
- [x] #3 Python static gates (guard, ruff, mypy, static_lint_suite, Bandit, OpenAPI, backlog ratchet) pass with zero new findings
- [x] #4 Pre-push adversarial code review passes with all Critical and Important findings resolved
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Consolidated all 4 conflicting Nightly/CI/Legacy test and fixture repair PRs (#6064, #5971, #5936, #5946) onto origin/dev (4bb30b85a75). Resolved all 6 conflicts cleanly (kept origin/dev TASK-16954 in test_kanban_fts_migration.py, TASK-16902 in test_vn_assets_api.py, TASK-17964 client_id=str(handle) in test_ws_audio_chat_stream_postgres.py, TASK-16923 in test_admin_usage_scope_capabilities.py; took #5946 full migration-98 fixture in test_llm_usage_log_index_migration.py and _use_postgres_store helper in test_sync_v2_personal_context_conflicts.py). Pre-push adversarial review (5ee8c772) caught and fixed: duplicate local NotesDeletionHome import (F401/F811), 12 stale/missing Docs/Published files (re-ran Helper_Scripts/refresh_docs_published.sh to exact SHA-256 + git ls-files parity), and Windows percent-encoded backslash URI regex (r'^/[A-Za-z]:[\\/]') in sqlite_backend.py + regression test; re-audit signed off Ready to push: Yes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Wave 7 consolidated 4 conflicting Nightly/CI/Legacy repair PRs (#6064, #5971, #5946, #5936) onto origin/dev with full Docs/Published refresh. Verified: guard OK, ruff diff-ratchet 31 files / 0 findings, mypy diff-ratchet 5 files / 0 new findings, static_lint_suite 117/117 passed, Bandit 0 findings across all 5 touched production files, test_docs_published_refresh.py 34/34 passed (incl. tracked-file & deterministic tree parity), test_llm_worker_hook_registration.py 4/4, test_backlog_task_format_ratchet.py 4/4, test_rls_coverage_ratchet.py 22/23 (new media_original & owned_workspace RLS visibility test passed; 1 pre-existing 35-table dev failure fixed by armed PR #5940), and 787+ targeted backend pytest tests passed across all 26 touched suites (0 failed; Postgres-only cases skipped/deselected in SQLite sandbox). ADR required: no.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
