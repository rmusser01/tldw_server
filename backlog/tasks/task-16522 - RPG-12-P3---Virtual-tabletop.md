---
id: TASK-16522
title: RPG 12 P3 - Virtual tabletop
status: Done
labels:
- rpg
- P3
dependencies:
- TASK-16515
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Support maps, tokens, spatial movement and visual encounters within shared campaigns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Load and persist a scene map and place tokens linked to participants.
- [x] #2 Synchronize permitted movement and encounter state with player-specific visibility.
- [x] #3 Test reconnect, competing moves, GM-only data and keyboard-accessible controls.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 12 of 12. Dependencies track the requested delivery order.
ADR assessment: Existing ADR-345 pins continued scenes and proposed ADR-347 narrows guest reads and moves. No additional ownership rule. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required: no new decision. Uses the proposed ADR-345 continuation and ADR-347 participant visibility boundaries plus ADR-069 and ADR-325. Verification: 274 backend RPG tests passed, including database replay, visibility, revocation, cursor conflicts, custom checks and moves. All 105 RPG Vitest cases passed across the component run and workspace rerun. Chromium keyboard creation, placement on C2, phone-width layout and reload passed with mocked routes. ESLint, scoped strict TypeScript (27 files), Bandit, Ruff, OpenAPI regeneration and diff checks passed. Separate API tests use test principals. An end-to-end live model and two-account deployment remains unverified. See TASK-16465 for unrelated route inventory failures.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added the shared terrain editor and keyboard grid, visible and private tokens, per-turn player movement, session refresh and continuing map checkpoints. Included review fixes for custom targets, public labels and read-only accounts tracked in TASK-16525 and TASK-16515.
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
