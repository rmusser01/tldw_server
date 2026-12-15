---
id: TASK-16038
title: 'Phase 3B: Restore /companion as Companion Memory & Goals spoke refactored
  to DESIGN.md tokens'
status: Done
labels:
- webui
- ux
- companion
- phase-3
dependencies:
- TASK-16036
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Address P0-1, P0-4, and Product Decision #3: rewire /companion (option-companion.tsx) to render a refactored, DESIGN.md-compliant Companion Memory & Goals workspace built from CompanionPage capabilities (Goals CRUD, manual check-ins, Knowledge Cards + provenance, Reflections + inbox status, Companion Preferences, Purge/Rebuild controls). Replace hardcoded slate/amber-50 gradients with semantic light/dark tokens, support ?section= and ?id= deep links from Home Continue Working -> Goals and Reflections rows, and update route metadata and parity contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 /companion renders Companion Memory & Goals (not a duplicate of /) with full Light/Dark DESIGN.md semantic tokens
- [x] #2 Goals CRUD, check-ins, knowledge provenance, reflections, preferences, and lifecycle purge/rebuild remain functional and strictly gated on Personalization opt-in
- [x] #3 Deep links /companion?section=goals&id=... and /companion?section=reflections&id=... highlight or open the target item
- [x] #4 Route metadata, unit tests, and WebUI/extension home parity tests are updated and green
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no (governed by Docs/ADR/096-webui-home-control-center-and-multi-persona-hub.md).
Governing ADR renumbered to Docs/ADR/137-webui-home-control-center-and-multi-persona-hub.md (TASK-16032).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Completed Phase 3B: refactored CompanionPage.tsx to DESIGN.md semantic Light/Dark tokens with Back to Home navigation, scoped Personalization consent gate, and ?section=&id= deep-link selection + auto-provenance; rewired /companion (option-companion.tsx + companion.tsx) to Companion Memory & Goals; updated route-metadata.ts, option-companion.test.tsx, companion-home.page.ts, and companion-home.web-mocks.ts; added CompanionPage.test.tsx. Verified 5 Vitest files (25 tests) passing.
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
