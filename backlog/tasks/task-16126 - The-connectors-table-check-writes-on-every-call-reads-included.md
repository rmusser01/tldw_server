---
id: TASK-16126
title: The connectors table check writes on every call, reads included
status: To Do
labels:
- connectors
- authnz
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found by reading for TASK-15682 (2b, Ruling 2). ensure_connectors_tables runs _mark_sources_needing_rescan (Connectors_DB.py:24-63, :446) on every call, and it is reached from reads: get_source_by_id, get_policy, get_account_for_user, get_account_tokens. On SQLite a deferred-mode connection from pool.acquire() then keeps the write lock from that first write until a commit, so a reading route can hold the database's only write lock across a provider call; 2b moved the connectors routes to get_login_db_connection (statement autocommit), which bounds this but still writes on every read. On PostgreSQL the check upserts external_source_sync_state rows inside whatever transaction the caller holds; with the request transaction this made trigger_source_sync wait on itself (reserve_source_sync_job updates the same row on another connection), found by reading.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A test shows that a read-only connectors call (for example get_policy or get_source_by_id) writes to the database
- [ ] #2 The table check runs once per database (or writes only when a row needs it), and that test passes on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-16074 to avoid collision with open PR #4390.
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
