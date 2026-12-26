---
id: TASK-18263
title: Let Watchlist audio briefings use a submit-only Scheduler
status: To Do
labels:
- watchlists
- scheduler
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audio briefings report queue_unavailable when the Scheduler has no local worker pool, because _ensure_workflows_queue_has_worker calls scale_workers, which returns 0. Collection and text delivery accept that setup through the shared ensure_schedule_queue_worker helper. No app code starts a submit-only Scheduler today, so nothing fails yet. Found in the review of the 2026-12-26 dev merge into PR 5965.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Audio briefings are queued when worker_pool is None
- [ ] #2 A full local pool still reports queue_unavailable
- [ ] #3 A test covers both cases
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
