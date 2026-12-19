---
id: TASK-16823
title: Make Notes Graph loaded-node search a keyboard-accessible combobox
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the shared suggestion relationships for #3132 N24. Keep focus on the field while browsing matching graph nodes and preserve existing graph selection behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Expose a named combobox and linked listbox with an active option, keyboard navigation and a usable empty state.
- [x] #2 Enter and pointer selection agree. Escape and blur close results without changing the query, including during keyboard navigation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared combobox option IDs and existing graph selection callback. bunx vitest run --maxWorkers=2 NotesGraphCanvas.graph-view NotesGraphToolbar.i18n NotesGraphWorkspace.permission NotesManagerPage.stage22.accessibility-regression useComposerCombobox chat-notes-color-classes.guard passed 55 tests. Shared hooks, strict TS, ratchet, scoped tsc, and diff checks passed. Bandit directory scan found no applicable Python. Playwright toolbar fixtures at 320 and 1024px passed both client builds with wrapping arrow navigation, scrolling, dismissal, empty results and click or tap. Playwright test e2e/workflows/notes-graph-suggestions.spec.ts --project=chromium --grep 'keeps the graph toolbar' passed 1 test after adding a local auth/me fixture and allowing 360 seconds for local Webpack startup via a temporary config. No skips.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Expose loaded graph results as a shared combobox with keyboard and pointer selection, scrolling and accessible empty feedback. Keep the query on dismissal.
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
