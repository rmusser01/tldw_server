---
id: TASK-16465
title: RPG 05 P1 - Dedicated RPG workspace
status: Done
labels:
- rpg
- P1
dependencies:
- TASK-16464
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give players and GMs one place to manage campaigns and play in the WebUI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Browse, create, continue and archive campaigns and sessions.
- [x] #2 Show linked chat, game state, rulebook lookup, dice and pending changes with review actions.
- [x] #3 Test usable keyboard and narrow layouts, loading, errors, reconnect and a complete session flow.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 5 of 12. Dependencies track the requested delivery order.
ADR required: no. A new route uses existing OptionLayout and ADR-069 API contracts and ADR-325 strict frontend checks. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md.
ADR required: no. Uses the existing per-owner event log, ADR-345 replay boundary, ADR-069 API types and ADR-325 frontend checks. Verification: 17 workspace and 3 composer tests passed. Chromium mobile keyboard create, write and reload flow passed using mocked API data. Scoped TypeScript and ESLint passed. Two broader route governance assertions for /chat/agent remain unrelated. Bandit not applicable to UI-only changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Published the local /rpg workspace route with campaigns, linked turns, review, rules and dice. Preserved drafts across reordering and retained retry identities.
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
