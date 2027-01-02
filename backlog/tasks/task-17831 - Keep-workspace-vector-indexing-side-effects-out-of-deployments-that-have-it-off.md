---
id: TASK-17831
title: Keep workspace vector indexing side effects out of deployments that have it
  off
status: To Do
labels:
- jobs
- workspaces
- backend
dependencies:
- TASK-12020.45
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Small differences left with WORKSPACE_VECTOR_INDEX_ENABLED off, found in the TASK-12020.45 Task 7 reviews. None change results.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Jobs startup recreates the jobs_vector_ready function and the epoch trigger only when they are missing or changed
- [ ] #2 The clone snapshot check for changed text runs only when the feature is on, or the reason to run it always is documented
- [ ] #3 Vector fields are omitted from source responses, not null, when the feature is off, or the null contract is documented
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
