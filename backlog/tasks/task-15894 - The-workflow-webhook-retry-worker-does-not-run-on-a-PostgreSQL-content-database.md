---
id: TASK-15894
title: The workflow webhook retry worker does not run on a PostgreSQL content database
status: To Do
labels:
- workflows
- postgres
dependencies:
- TASK-15683
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On a PostgreSQL content database nothing retries a failed workflow completion webhook. The retry worker (services/workflows_webhook_dlq_service.py) reads its due rows through WorkflowsDatabase.list_webhook_dlq_due, which calls a helper, _fetchall_backend, that does not exist, so every pass raises. TASK-15683 repaired the same defect in list_webhook_dlq_all (the administrator's retry list, which the take-back sweep reads) and left the worker alone on purpose: with its read repaired the worker would run on PostgreSQL for the first time, and its path there has two more defects. It writes its next attempt time as UTC text without a zone into a TIMESTAMPTZ column, which a server east of UTC reads as already due, so all attempts go out back to back. And a PostgreSQL error is not in the exception tuple of its loop, so one database error ends the worker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a PostgreSQL content database the retry worker reads its due rows and retries a failed completion webhook, proven by a test that runs on both backends
- [ ] #2 The next attempt time is stored with its zone, and a retry is not due before its backoff has passed whatever the database session's time zone
- [ ] #3 A database error in one pass is logged and the worker goes on with the next pass
- [ ] #4 The CHANGELOG says that webhook retries now work on PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30 with the TASK-15683 pull request; found by that task's test of the retry drop on both backends and by the re-review of its fix round. Deliveries that failed while the worker could not run are still in workflow_webhook_dlq: decide whether the first working pass sends that backlog or drops rows older than a limit.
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
