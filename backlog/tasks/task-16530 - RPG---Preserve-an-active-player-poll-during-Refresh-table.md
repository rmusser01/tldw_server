---
id: TASK-16530
title: RPG - Preserve an active player poll during Refresh table
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In TASK-16528 the host refresh queued behind the active poll but the player Refresh table button canceled its in-flight shared read at 36 ms and started a replacement at 24 ms. Verify the button against TASK-16501 and exercise it under two live accounts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce an in-flight shared session poll and ensure manual refresh preserves it and gets fresh data.
- [x] #2 Verify host and player refresh in the live replay with no suppressed status or timeout changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test a pending player poll with manual refresh. Use the existing RPG refresh scheduling under proposed ADR-347, with no new architecture decision. Verify on the existing live replay.
The player button called refetch directly and cancelled an active read. The failing regression test now passes with the same useRpgRefresh hook as the host. All four in-flight refresh trials on each account returned two 200 responses in order, with no further cancelled reads over five minutes. Verified 238 tests, focused TypeScript, formatting and ESLint. Bandit found no Python files in this UI scope. Evidence and plan results in Docs/superpowers/evidence/TASK-16528/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Queue manual player refresh behind the active poll and fetch current shared state once it finishes.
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
