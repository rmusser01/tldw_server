---
id: TASK-16464
title: RPG 04 P0 - Dice and check endpoints
status: To Do
labels:
- rpg
- P0
dependencies:
- TASK-16463
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let clients and agents roll dice and resolve checks using the bundled adapters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 REST and MCP support standard dice, Fate dice and adapter-specific checks.
- [ ] #2 Persist results as reviewable or committed roll events and replay retries without rerolling.
- [ ] #3 Validate bounds, permissions, stale state and result consistency across transports.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 4 of 12. Dependencies track the requested delivery order.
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
