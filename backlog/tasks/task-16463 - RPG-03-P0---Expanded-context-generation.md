---
id: TASK-16463
title: RPG 03 P0 - Expanded context generation
status: To Do
labels:
- rpg
- P0
dependencies:
- TASK-16462
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give the model the relevant gameplay state within a bounded context.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Include actors, inventory, quests, clocks, locations and factions alongside scene, NPCs, notes, rulings and optional rules.
- [ ] #2 Prefer relevant state and report omissions without exceeding the requested budget.
- [ ] #3 Exercise deterministic output and oversized campaigns in unit and API tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 3 of 12. Dependencies track the requested delivery order.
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
