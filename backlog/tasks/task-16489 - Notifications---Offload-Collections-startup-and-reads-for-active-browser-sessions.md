---
id: TASK-16489
title: Notifications - Offload Collections startup and reads for active browser sessions
status: Done
labels:
- notifications
- performance
- postgres
references:
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-16486 live stack samples also showed synchronous Collections startup, list, count and notification stream reads on the main event loop for each signed-in profile. Avoid stalling independent requests while retaining owner access and stream behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Prove database initialization and notification stream reads are off the loop and close correctly.
- [x] #2 Retain list and unread responses, cursor reset, coalescing and replay on the existing notification tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
No new ADR required. Preserve ADR-020 content backend behavior. Observed in TASK-16486 with two active browsers.
Observed synchronous notification reads and owner opens on the server thread. Added off-loop and cancellation coverage including late opens and in-flight stream reads. 398 tests passed across notifications, dependent stores, RPG and Notes. Ruff passed. No new Bandit findings. No known skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Collections startup and browser notification reads run off the API loop. Stream handles close after pending database work finishes.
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
