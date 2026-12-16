---
id: TASK-16486
title: RPG - Investigate slow campaign loads and unconfirmed shared actions under
  host contention
status: To Do
labels:
- rpg
- performance
- uat
references:
- Docs/superpowers/evidence/TASK-16482/README.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16484, while this host was heavily loaded, Chrome aborted a campaign read and a posted shared action appeared as Save unconfirmed. The action committed once and the next move was not submitted. The database had spare slots and no pool timeout. Investigate request latency and user recovery independently of pool ownership.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Measure campaign read and action latency with normal and delayed responses, including any ChaCha health probe or cache rebuilding delay.
- [ ] #2 Confirm how a player recovers a committed action after a client timeout and can move without duplicating the action or overriding concurrent changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found with the standard 10-second browser timeout. Compare a longer browser wait with the unmodified server settings. See Docs/superpowers/evidence/TASK-16482/README.md. This is separate from the checkout fix in TASK-16485.
One committed message at sequence 17 was confirmed by re-reading shared state. Reloading and rejoining with a longer client deadline allowed a new post and immediate move. Two owner health evictions were seen with spare content connections. No change to application timeout policy was made.
The complete live run recorded six unhealthy-cache warnings, including repeated warnings for the same owner, with no native checkout errors. Browser requests used the standard wait at first and 90 seconds during the replay. See TASK-16484 for the measured results.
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
