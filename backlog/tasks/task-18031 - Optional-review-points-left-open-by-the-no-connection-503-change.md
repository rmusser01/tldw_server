---
id: TASK-18031
title: Optional review points left open by the no-connection 503 change
status: To Do
created_date: 2026-12-26 07:12
dependencies:
- TASK-17985
labels:
- database
- api
priority: low
references:
- https://github.com/rmusser01/tldw_server/pull/6053
updated_date: 2026-12-26 07:18
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review of PR 6053 (TASK-17985) left these minor points open. All were accepted there. This task only records them.

1. tldw_Server_API/app/services/workflows_scheduler.py: a background rescan that finds no PostgreSQL connection now retries within 5 seconds instead of 30, and skips research-wait recovery for that round. Accepted because it recovers sooner and the skipped work runs on the next successful round.
2. tldw_Server_API/app/api/v1/endpoints/acp_schedules.py: an ACP schedule create that loses the connection just after saving can wait for the pool timeout twice, once in create and once for the read-back, before it answers 201. Accepted because the answer is still correct, only slower.

Three older points from the same review concern a connection that PostgreSQL dropped while it was idle. Each costs one failed request, never an empty or false answer.

3. PostgreSQLBackend.apply_scope (core/DB_Management/backends/postgresql_backend.py), used by Media DB get_connection (media_db/runtime/connection_lifecycle.py) on a connection cached in the current context: raises a plain DatabaseError, so the answer is 500 rather than 503. Left out because swapping the connection there could hide lost uncommitted work.
4. ChaChaNotes' cached per-thread connection outside a request operation (core/DB_Management/ChaChaNotes_DB.py, the non-SQLite reuse branch): one plain CharactersRAGDBError, then it reconnects.
5. Prompt Studio's cached reader (core/DB_Management/PromptStudioDatabase.py, _get_thread_connection): one plain error, then it reconnects.

Not a defect: a connection lost between checkout and the statement stays a plain DatabaseError on purpose, because a write may already have run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The workflows rescan point is fixed with a test that failed first, or closed with a recorded reason
- [ ] #2 The ACP schedule create point is fixed with a test that failed first, or closed with a recorded reason
- [ ] #3 Each of the three idle-drop points is fixed with a test that failed first, or closed with a recorded reason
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
