---
id: TASK-16656
title: Share Notes Dock wikilink selection and keyboard behavior (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the same suggestion controls as Notes and Chat. Preserve IME and modified keystrokes, keep the dock open while dismissing suggestions, and track the highlighted note when results change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 IME and modified keys do not commit links or close the dock during composition.
- [x] #2 Normal arrows, Escape, Enter and Tab use the active suggestion and maintain accessible focus across result updates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing shared combobox, selection and suggestion helpers. Both regression tests failed before the implementation. Chromium also reproduced unwanted ArrowDown capture before the fix. bunx vitest run --maxWorkers=2 NotesDockPanel useComposerCombobox NotesManagerPage.stage7.wikilinks WikilinkSuggestionList passed 98/98 in 10 files. Playwright Chromium with the mounted Dock and two fixture notes confirmed simulated composition and modified keys, dismissal, focus, active option and insertion of the second note. OS IME remains untested. Shared UI lint, strict tsc, scoped tsc, strict ratchet, copy lint and git diff --check passed. No documentation or Python changes needed for this interaction fix.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share suggestion keys with Notes, preserve the selected note by ID during archive refresh, and keep composition keys from inserting a link or closing Quick note.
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
