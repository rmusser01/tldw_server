---
id: TASK-16529
title: RPG - Verify campaign read cancellation when switching from Play Solo to Join
  a Game
status: Done
labels:
- rpg
- webui
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During TASK-16528 baseline navigation Chrome recorded one GET /rpg/campaigns with net::ERR_ABORTED after 86 ms as the player immediately selected Join a Game. Joining succeeded. Distinguish expected unmount cleanup from an interrupted active request and check whether a visible error or retry is needed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce an immediate mode switch and identify the lifetime of the cancelled read.
- [x] #2 Confirm the new mode remains usable and active table or session reads are unaffected. Cover any required fix with tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Verify the route change with a pending campaign request in the workspace test. The new table must be independent of the former query.
The owner query consumes the TanStack Query abort signal. Switching modes removes its last observer and intentionally aborts that obsolete read. The new test switched modes mid-request and successfully joined the table. No production fix needed. The test is part of the 238 passing checks. Bandit found no Python files in this UI scope. Evidence and plan results in Docs/superpowers/evidence/TASK-16528/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Confirmed expected Solo view teardown and tested immediate joining without an error or interruption to the new table.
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
