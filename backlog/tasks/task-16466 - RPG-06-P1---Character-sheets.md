---
id: TASK-16466
title: RPG 06 P1 - Character sheets
status: Done
labels:
- rpg
- P1
dependencies:
- TASK-16465
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Manage system-specific player attributes, resources, abilities and progression.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 View and edit validated sheets for D&D 5e SRD, Pathfinder 2e and Fate Core.
- [x] #2 Apply resource and advancement changes through the event history and use sheet modifiers for checks.
- [x] #3 Test invalid updates, continuity and historical replay for each system.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 6 of 12. Dependencies track the requested delivery order.
ADR assessment: No new architecture decision. Existing ADR-345 governs the event baseline, ADR-069 governs API types and ADR-325 the UI. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required: no. Uses the existing per-owner event log, ADR-345 replay boundary, ADR-069 API types and ADR-325 frontend checks. Verification: 40 sheet, dice and adapter tests, two API tests and 30 combined UI tests passed. Chromium workflow and strict TypeScript passed. Bandit found no runtime issues. Regenerated the OpenAPI fingerprint.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Implemented editing, stored resource and level changes, and checks using saved 5e scores, PF2e modifiers and Fate skills. Abilities are descriptive and advancement is manual.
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
