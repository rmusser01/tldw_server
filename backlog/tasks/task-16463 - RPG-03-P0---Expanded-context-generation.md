---
id: TASK-16463
title: RPG 03 P0 - Expanded context generation
status: Done
labels:
- rpg
- P0
dependencies:
- TASK-16524
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give the model the relevant gameplay state within a bounded context.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Include actors, inventory, quests, clocks, locations and factions alongside scene, NPCs, notes, rulings and optional rules.
- [x] #2 Prefer relevant state and report omissions without exceeding the requested budget.
- [x] #3 Exercise deterministic output and oversized campaigns in unit and API tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 3 of 12. Dependencies track the requested delivery order.
ADR required: no. Extends the existing bounded RPG context builder without changing persistence or ownership.
ADR required: no. The established context projection remains owner-scoped and bounded. Verification: 16 context tests including randomized Unicode and budgets passed, plus the linked character flow with a mocked provider. Ruff, diff check and application Bandit passed.
REST bounded context regression passed. 17 context tests passed, including title-only scenes from the workspace. Bandit and Ruff checked the runtime changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Rank committed actors, quests, inventory and world state for REST, MCP and saved character turns while keeping hard context limits.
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
