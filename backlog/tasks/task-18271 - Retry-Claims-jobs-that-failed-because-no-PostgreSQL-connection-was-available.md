---
id: TASK-18271
title: Retry Claims jobs that failed because no PostgreSQL connection was available
status: To Do
labels:
- claims
- jobs
- postgresql
dependencies:
- TASK-17920
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Claims analytics export, review metrics and cluster rebuild jobs treat a failed PostgreSQL checkout (ConnectionUnavailableError, TASK-17920) as permanent, so a short outage fails the job for good. Retry them with the existing backoff and attempt limit. Found in the review of PR 6031, and must merge after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A Claims job that fails because no PostgreSQL connection was available is retried with the existing backoff and attempt limit
- [ ] #2 Any other DatabaseError keeps its current handling
- [ ] #3 Every Claims job type is checked for running again after a partial run, and any that is not safe is made safe or left out with the reason recorded
- [ ] #4 An outage during a media claims rebuild leaves the old claims active, and the retry replaces them once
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
