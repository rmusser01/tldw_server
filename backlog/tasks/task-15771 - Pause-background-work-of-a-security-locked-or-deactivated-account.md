---
id: TASK-15771
title: Pause background work of a security-locked or deactivated account
status: To Do
labels:
- authnz
- security
dependencies:
- TASK-15679
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 4a of the session feature (design section 4): queued, scheduled and retried background work of a locked or deactivated account waits or is skipped, and resumes on unlock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Workflow, watchlist and ACP schedules, scheduled-task automations, companion reflections and claims review metrics skip a blocked owner's fires and do not catch up
- [ ] #2 Core Scheduler tasks of a blocked owner complete as skipped and close the records waiting on them; workflow and meetings webhook retries of a blocked owner wait without spending an attempt
- [ ] #3 A running workflow of a blocked owner is cancelled with reason owner_blocked and starts no further step (ADR 104)
- [ ] #4 A failed lookup of blocked owners never stops other owners' work, never raises into a claim and is logged; the API's event loop never waits on it
- [ ] #5 ADR 104 records the pause and what it does not reach
- [ ] #6 Jobs of a locked or deactivated owner are not claimed and keep their retry count; after the unlock or reactivation the pause lifts in each process within 30 seconds plus one read, and the job is claimed at the worker's next poll; tests on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15701 on 2026-11-29: dev took that id meanwhile (the task 'Clarify password reset and sign-in emails') while this branch was not yet pushed. The plan, ADR 104, the design, the CHANGELOG and the code comments were updated with it.
2026-11-29: the first criterion was reworded after the records review of the finished branch. It said 'claimed within 30 seconds of the unlock', but the 30 seconds bound only when each process lifts the pause; a worker that has polled an empty queue backs off up to 30 seconds more. The reworded criterion is now the last in the list.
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
