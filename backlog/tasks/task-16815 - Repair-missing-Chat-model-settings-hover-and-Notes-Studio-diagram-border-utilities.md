---
id: TASK-16815
title: Repair missing Chat model settings hover and Notes Studio diagram border utilities
status: Done
labels:
- frontend
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The WebUI Tailwind configuration emits no CSS for hover:text-primary-hover or border-current/25. Use existing theme and paper colors. Refs #3132 N25.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 More settings uses a generated primary hover color and remains clickable.
- [x] #2 The diagram badge has a generated border color in normal and paper views.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the primary foreground text role on hover and existing diagram border colors without changing theme or lint policy. Two red regressions, then vitest run NotesManagerPage.stage44.notes-studio-view ModelParamsPanel. passed 25 tests. Playwright Chrome verified compiled WebUI CSS on the extracted settings button and actual diagram card at 320/390/1280 in light and dark themes, including light paper. Strict TS, scoped TS, ratchet and shared lint passed. No Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Fixed two utilities that generated no CSS. The settings action now has a visible hover state and diagram labels follow the enclosing card border.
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
