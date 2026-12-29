---
id: TASK-16892
title: Navigate Notes Timeline by month (#3131 N16)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make long groups easy to navigate without opening a note.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer a jump control for multiple visible date groups using their local labels.
- [x] #2 Focus the chosen heading and keep month headings visible while scrolling.
- [x] #3 Verify keyboard navigation, scroll behavior and the single-month state.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The sidebar reuses existing local timeline groups with no storage or API changes.
Regression checks initially failed on the missing combobox and inaccurate day description. In apps/packages/ui, node_modules/.bin/vitest run --maxWorkers=1 NotesSidebar NotesManagerPage.nl09.timeline-timezone notes-timeline.nl09 NotesManagerPage.stage39.organization-model passed 59 tests in 15 suites. Chromium with 20 local fixture notes at 1440x760 verified Enter, ArrowDown, Enter focused September 2026, the heading remained visible after scrolling 95px, and Tab focused the first September note. Verified the corrected month description. Shared hooks, strict TypeScript, strict ratchet, WebUI typecheck and extension compile passed. No Python changes for Bandit. Jump targets cover the current results page only. Virtualization and cross-page navigation remain separate work.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Add sticky Timeline month headings and a keyboard-accessible month picker for multiple groups. Describe the monthly grouping in WebUI and extension.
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
