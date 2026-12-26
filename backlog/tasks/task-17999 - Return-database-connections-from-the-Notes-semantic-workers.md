---
id: TASK-17999
title: Return database connections from the Notes semantic workers
status: To Do
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
From the review of TASK-17997. notes_semantic_maintenance.py and notes_semantic_index_worker.py read on one thread and close on another, so on PostgreSQL the connections they take are not returned (ADR-080). Both are off by default. Do not hold one operation through provider calls. shared_workspace_clone_jobs_worker.py also leaves the owner database read of its second access check open. A full pool also raises PoolTimeout, which chat saving does not turn into a clear error.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 No connection is left after a maintenance pass, an index job or a clone reconciliation, with a PostgreSQL test for each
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
