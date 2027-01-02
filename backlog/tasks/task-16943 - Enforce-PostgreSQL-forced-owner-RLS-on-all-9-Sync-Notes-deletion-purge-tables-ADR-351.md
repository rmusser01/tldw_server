---
id: TASK-16943
title: Enforce PostgreSQL forced owner RLS on all 9 Sync Notes deletion/purge tables
  (ADR-351)
status: Done
labels:
- security
- database
- rls
- sync
- ratchet
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Add PostgreSQL ENABLE+FORCE owner-scoped RLS policies for all 9 sync_notes_deletion_* and sync_notes_purge_* tables in pg_rls_policies.py and SyncDatabase.ensure_schema(), record the Sync Notes PG RLS tenancy rule in ADR-351, wire non-escalating sync_owner_rls_scope for explicit owner-keyed internal/background/CLI paths (including replacing raw backend.connect() in _existing_owner_rows), and verify with live non-superuser PostgreSQL RLS isolation tests.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ADR-351 written and indexed in Docs/ADR/README.md documenting forced owner RLS and non-escalating sync_owner_rls_scope rules
- [x] #2 All 9 sync_notes_* tables enforce PostgreSQL ENABLE + FORCE + owner_id CREATE POLICY atomically in SyncDatabase.ensure_schema() via pg_rls_policies.py
- [x] #3 _existing_owner_rows and explicit owner-keyed internal/retention paths apply non-escalating sync_owner_rls_scope without ever overriding an active request scope.user_id
- [x] #4 Live non-superuser PostgreSQL RLS isolation tests pass for all 9 tables, cross-tenant denial, unscoped/admin denial, and _existing_owner_rows
- [x] #5 rls_coverage_ratchet marks all 9 sync_notes_* tables as covered; ruff, mypy, Bandit, and backlog checks pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: yes (Docs/ADR/351-sync-notes-purge-postgres-rls.md — establishes durable PostgreSQL forced-owner RLS and non-escalating tenant scope boundary for Sync_DB Notes deletion/purge tables). ID TASK-16943 verified > highest open PR task ID (TASK-16942); ADR-351 verified > highest open PR ADR (ADR-350).
Verification on origin/dev (a84849a9c68):
- rls_coverage_ratchet scan: all 9 sync_notes_* tables verified in policy_tables (together with TASK-16942 / PR #5940, eliminates all 44 dev RLS ratchet regressions)
- Live Docker PostgreSQL non-superuser RLS + deletion ledger tests (test_sync_notes_purge_rls_postgres.py + test_notes_deletion_ledger.py): 31 passed, 0 failed
- Backlog format + ID checks: 15 passed
- ruff diff-ratchet (5 files): 0 findings; mypy (3 source files): 0 issues; bandit -q -ll: 0 findings; guard_python_suppressions_and_todos.py --base origin/dev: 0 findings
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Enforced PostgreSQL ENABLE+FORCE owner-scoped RLS on all 9 Sync_DB Notes deletion/purge tables via pg_rls_policies.py and SyncDatabase.ensure_schema(), recorded ADR-351, replaced raw backend.connect() in _existing_owner_rows with a pooled transaction under non-escalating sync_owner_rls_scope (also wired into CLI and Sync retention), and verified cross-tenant and unscoped/admin denial on live non-superuser PostgreSQL.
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
