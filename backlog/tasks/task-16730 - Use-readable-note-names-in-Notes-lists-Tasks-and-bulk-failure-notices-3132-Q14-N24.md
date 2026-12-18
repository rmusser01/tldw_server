---
id: TASK-16730
title: Use readable note names in Notes lists, Tasks and bulk failure notices (#3132
  Q14 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep internal IDs out of fallback titles, error feedback and Task target options while preserving correct selection and retry routing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Localize blank titles and distinguish duplicates in lists and note target pickers.
- [x] #2 Use readable labels for sidebar, duplication, bulk failures and retries.
- [x] #3 Verify keyboard selection, IDs and notifications with component tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Share presentation labels within Notes without changing API identity or note contents.
Reproduced four raw or blank title bugs and the loss of numbering when only one note needs retry. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 --testTimeout=60000 --hookTimeout=120000 NotesManagerPage.nl05.bulk.test.tsx NotesTasksWorkspace.announcements.test.tsx NotesSidebar.collection-view.test.tsx NotesListPanel.stage16.bulk-selection.test.tsx NotesManagerPage.stage6.manual-links.test.tsx NotesManagerPage.stage38.productivity-extensions.test.tsx NotesListPanel.stage17.large-list.test.tsx NotesManagerPage.stage12.recent-notes.test.tsx NotesUxRemediation.adr142.test.tsx NotesManagerPage.stage16.bulk-add-tags.test.tsx NotesListPanel.stage18.accessibility-selected-state.test.tsx passed 151/151. Playwright Chrome with NotesTasksWorkspace and mock services at 360px verified keyboard selection of the second untitled note, no listbox IDs and correct creation target. Copy lint suite passed 19/19 and both scans passed. Shared hooks lint, strict project, ratchet, scoped UI tsc and git diff --check passed. Existing saved recent titles are not rewritten. No Python changes for Bandit or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share readable, collision-aware labels across Notes lists, task targets, manual links and bulk error feedback. Preserve note IDs for actions and the original failure label during tag retries.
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
