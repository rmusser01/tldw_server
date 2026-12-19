---
id: TASK-16813
title: Support keyboard access to side-panel Chat search result and preview Copy menus
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared action menu for both Chat retrieval Copy buttons so keyboard and touch users can select a format. Refs #3132.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Result and preview triggers expose expanded state and focus the first format.
- [x] #2 Escape restores focus and selecting a format invokes the existing copy action.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both existing Copy actions can reuse MenuButton and retain their existing formatter.
Vitest run RagSearchBar.test useRagResultsDisplay MenuButton.test passed 11 tests after two red trigger tests and one red dialog containment check. Playwright Chrome showed the modal redirected focus outside a body portal. With the menu mounted inside the dialog, both extracted triggers and the results hook passed Escape, ArrowDown, Enter and clipboard stub checks at 320/390/1280. Strict TS, scoped TS, ratchet and shared lint passed. No Python to scan.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Made Copy accessible by keyboard and click in search results and previews. MenuButton accepts an optional Ant popup container to preserve dialog focus.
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
