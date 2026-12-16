---
id: TASK-16488
title: Jobs - Keep notification bridge database work off the API event loop
status: Done
labels:
- jobs
- notifications
- performance
dependencies:
- TASK-16486
references:
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16486 traced event loop stalls to synchronous Collections and jobs database work in the background notification poll. Isolate blocking calls while retaining cursor, lease, preference and cancellation behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Add a regression proving notification database operations and event reads run off the event-loop thread.
- [x] #2 Keep lease, checkpoint, replay and notification behavior passing and verify a delayed poll no longer stalls unrelated requests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve current bridge protocol and ADR-020. Verify with the default-settings RPG replay.
An ordinary PostgreSQL notification poll took 10.697 s with 10.740 s of event loop lag. An injected 11.5 s database delay reproduced the Chrome 10,003 ms campaign abort. The control request took 189 ms.
The regression caught synchronous DB work in the original poll. Now the same 11.5 second hold ran on asyncio_6 from 295.096 to 306.600 seconds. A campaigns GET completed at 295.542 with HTTP 200 in 159 ms in Chrome. The unmodified code aborted at 10003 ms. 398 tests passed. Ruff and Bandit found no new issues. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Moved synchronous bridge operations to workers, bounded the Jobs context to the read, and kept cancellation inside the lease lock.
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
