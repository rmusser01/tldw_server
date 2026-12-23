---
id: TASK-16072
title: sessions_repo.update_last_activity never commits on SQLite
status: Done
labels:
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682, not reproduced. AuthnzSessionsRepo.update_last_activity (repos/sessions_repo.py) runs its UPDATE on a connection from db_pool.acquire() and never commits, so on SQLite the update is rolled back when the connection is released, and any error is swallowed. last_activity would then never move on SQLite.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A test shows that on SQLite AuthnzSessionsRepo.update_last_activity moves sessions.last_activity forward and normalize_session_token_hash persists the new hash; the PostgreSQL session schema test pins both there.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
AuthnzSessionsRepo.update_last_activity and normalize_session_token_hash now commit their writes on SQLite (they ran on an acquired connection that was never committed). Commit dbe2646064. Tests: AuthNZ_SQLite/test_authnz_sessions_repo_sqlite.py::test_session_activity_and_token_hash_updates_persist_on_sqlite; the PostgreSQL pin in AuthNZ/integration/test_authnz_session_schema_postgres.py; unit stub fix in AuthNZ/unit/test_session_refresh_cache.py. DoD #4: ruff S rules; Bandit not installed locally.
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
