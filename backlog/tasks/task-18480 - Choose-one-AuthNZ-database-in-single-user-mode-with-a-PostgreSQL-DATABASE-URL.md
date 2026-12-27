---
id: TASK-18480
title: Choose one AuthNZ database in single-user mode with a PostgreSQL DATABASE_URL
status: In Progress
labels:
- authnz
- database
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In single-user mode with a PostgreSQL DATABASE_URL and TLDW_USER_DB_BACKEND unset, DatabasePool ignores the URL and uses SQLite Databases/users.db, while AuthDatabaseConfig (RBAC permission checks, JWT refresh roles, Audio Studio media tickets), AuthNZ initialize, run_migrations, and admin backup and restore act on the PostgreSQL URL. Follow-up to TASK-13260.83, found during TASK-18040. The documented rule in Docs/Architecture/database-layer.md stays: single-user mode ignores a non-SQLite URL unless TLDW_USER_DB_BACKEND selects PostgreSQL.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 AuthDatabaseConfig chooses the same backend and SQLite file as DatabasePool for every combination of auth mode, TLDW_USER_DB_BACKEND and URL kind, proven in a subprocess without pytest-mode shortcuts.
- [ ] #2 AuthNZ initialize and run_migrations set up the SQLite file the pool uses when the PostgreSQL URL is ignored, and still use PostgreSQL when it is explicitly selected.
- [ ] #3 Admin backup and restore of the authnz dataset target the database the pool uses.
- [ ] #4 Before and after results, a real single-user server start and an independent review are recorded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
