---
id: TASK-16486
title: RPG - Investigate slow campaign loads and unconfirmed shared actions under
  host contention
status: Done
labels:
- rpg
- performance
- uat
references:
- Docs/superpowers/evidence/TASK-16482/README.md
- Docs/superpowers/evidence/TASK-16486/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16484, while this host was heavily loaded, Chrome aborted a campaign read and a posted shared action appeared as Save unconfirmed. The action committed once and the next move was not submitted. The database had spare slots and no pool timeout. Investigate request latency and user recovery independently of pool ownership.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Measure campaign read and action latency with normal and delayed responses, including any ChaCha health probe or cache rebuilding delay.
- [x] #2 Confirm how a player recovers a committed action after a client timeout and can move without duplicating the action or overriding concurrent changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found with the standard 10-second browser timeout. Compare a longer browser wait with the unmodified server settings. See Docs/superpowers/evidence/TASK-16482/README.md. This is separate from the checkout fix in TASK-16485.
One committed message at sequence 17 was confirmed by re-reading shared state. Reloading and rejoining with a longer client deadline allowed a new post and immediate move. Two owner health evictions were seen with spare content connections. No change to application timeout policy was made.
The complete live run recorded six unhealthy-cache warnings, including repeated warnings for the same owner, with no native checkout errors. Browser requests used the standard wait at first and 90 seconds during the replay. See TASK-16484 for the measured results.
Trace event-loop stalls, request timing, and owner cache probes. Fix demonstrated causes, exercise delayed response recovery and repeat the live replay with unchanged defaults. ADR assessment: no new decision anticipated. ADR-020 governs content persistence and ADR-080 governs ChaCha checkout ownership.
TASK-16490 moves the TTS history pass off the event loop. TASK-16491 shares PostgreSQL health checks so a slow probe cannot force a rebuild. Before the change, a 13.032 second owner acquisition coincided with one eviction and a 19.975 second event request. The first 398 regression tests and 263 startup and media tests passed.
TASK-16488, TASK-16489, TASK-16490 and TASK-16491 remove measured API loop stalls and inconclusive health-check rebuilds. Chrome aborted at 10003 ms before the fix. The same held notification open allowed a 159 ms refresh after repair. A separately delayed acknowledgment reproduced Save unconfirmed. Retry save reused version 16 and the same key, saved only event 17 and allowed the next action and immediate move. Test groups passed 398, 263 and 99, plus 25 focused cases. Ruff passed and Bandit found no new issues. No known skips. See TASK-16487 and linked evidence.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed blocking database work and the slow-probe rebuild. Verified retry, stale-write protection and immediate movement with the unchanged browser and pool defaults.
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
