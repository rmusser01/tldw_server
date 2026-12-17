---
id: TASK-16468
title: RPG 08 P1 - Encounter management
status: Done
labels:
- rpg
- P1
dependencies:
- TASK-16467
references:
- Docs/superpowers/plans/2026-12-15-rpg-gameplay.md
- Docs/Design/RPG-gameplay.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track participants, turn order, rounds, conditions and resource usage during encounters.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Start, advance, resume and finish an encounter with explicit participant order.
- [x] #2 Apply condition durations and resource changes consistently through events.
- [x] #3 Test round boundaries, unavailable participants, review and replay.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
RPG gameplay roadmap step 8 of 12. Dependencies track the requested delivery order.
ADR assessment: No new architecture decision. Existing ADR-345 governs the event baseline, ADR-069 governs API types and ADR-325 the UI. Plan: Docs/superpowers/plans/2026-12-15-rpg-gameplay.md. Design: Docs/Design/RPG-gameplay.md.
ADR required: no. Uses the existing per-owner event log, ADR-345 replay boundary, ADR-069 API types and ADR-325 frontend checks. Verification: 43 service, reducer and encounter tests plus one API test passed. 61 UI tests passed, including 13 tracker cases. Chromium phone-width workflow passed with mock data. Bandit found no issues. Ruff, ESLint and scoped strict TypeScript passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added encounter order, rounds, availability, timed conditions, sheet spending, active continuation, event history and the workspace tracker.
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
