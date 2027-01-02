---
id: TASK-16942
title: Resolve 35 of 44 RLS ratchet regressions (AST scanner, SQLite Prompt exemptions,
  watchlist_defaults PG RLS)
status: Done
labels:
- ci
- security
- database
- rls
- ratchet
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Teach Helper_Scripts/ci/rls_coverage_ratchet.py to resolve the 4 static Python DDL patterns already enforcing PostgreSQL RLS on 32 tables (media_original_*, owned_workspace_*, research_*), add verified SQLite-only exemptions for prompt_artifact_devices and prompt_artifact_receipts, and add PostgreSQL forced owner RLS + tenant-scoped transaction handling and tests for watchlist_defaults.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 rls_coverage_ratchet.py resolves tuple-unpack loops, generator expressions, tuple(prefix + x for x in (...)), and helper-passed tuple tables with unit tests covering each pattern and proving all 32 already-protected tables
- [x] #2 prompt_artifact_devices and prompt_artifact_receipts documented in rls_coverage_exemptions.txt as SQLite-only PromptsDatabase tables
- [x] #3 watchlist_defaults enforces PostgreSQL ENABLE + FORCE + owner-scoped CREATE POLICY with tenant-scoped DB operations and PostgreSQL RLS isolation test
- [x] #4 test_rls_coverage_ratchet.py regressions drop from 44 to only the 9 Sync_DB sync_notes_* tables (handled in PR 4); ruff, mypy, Bandit, and unit tests pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (extends existing static RLS ratchet scanner/exemptions and applies existing Watchlists_DB owner RLS convention from ADR-322/Watchlists_DB.py to watchlist_defaults). ID TASK-16942 verified > highest open PR task ID (TASK-16941).
Verification on origin/dev (43e5bbf7744):
- rls_coverage_ratchet scan: regressions dropped 44 -> 9 (only the 9 Sync_DB sync_notes_* tables remain for PR 4); 0 stale baseline improvements
- test_rls_coverage_ratchet.py (excluding whole-repo 9-table gate): 23 passed (including 2 new tests for tuple-unpack, genexp, prefix-comp, helper-iterable AST idioms and covered PG tables)
- Watchlists SQLite lifecycle tests (test_watchlist_identity_lifecycle.py -k 'not postgres'): 11 passed
- Watchlists live PostgreSQL tests (test_watchlist_identity_lifecycle.py -k 'postgres', including test_postgres_watchlist_defaults_enforces_forced_owner_rls on pg_restricted_backend): 13 passed
- Backlog format + ID checks: 15 passed
- ruff diff-ratchet (3 files): 0 findings; mypy (2 source files): 0 issues; bandit -q -ll: 0 findings; guard_python_suppressions_and_todos.py: 0 findings
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved 35 of 44 RLS ratchet regressions on dev: taught Helper_Scripts/ci/rls_coverage_ratchet.py to resolve 4 static Python DDL idioms already enforcing PostgreSQL RLS on 32 tables, added verified SQLite-only exemptions for prompt_artifact_devices and prompt_artifact_receipts, and added PostgreSQL ENABLE+FORCE owner RLS on watchlist_defaults with a live non-superuser PostgreSQL RLS isolation test.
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
