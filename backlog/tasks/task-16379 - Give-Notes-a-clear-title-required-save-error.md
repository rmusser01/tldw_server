---
id: TASK-16379
title: Give Notes a clear title-required save error
status: Done
labels:
- frontend
- notes
- copy
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4195
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Show an actionable localized instruction for the title-required Notes save rejection in #3132 Q14.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A title-required save failure tells the user to add a title and preserves the unsaved note.
- [x] #2 Other validation messages and retries retain their existing behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This maps one legacy server validation error through the existing shared save presenter. Plan: reproduce the raw copy in the editor, add the localized title requirement, and verify retained draft and existing failure behavior.
The integration regression reproduced the legacy API detail in the save status. Both save suites passed all 189 tests after the change. This includes retaining and saving the same draft after adding a title, unrelated validation errors, and retry policy. The English asset and generated extension locale have matching new copy. Scoped ESLint passed with existing hook warnings. Bandit found no Python files in the changed frontend scope. The change is to existing copy and requires no user documentation update.
Rebased #4195 onto dd0e3bb636. Renumbered from TASK-15994 because dev uses that ID for another task. New ID TASK-16379. The title-specific error matches the server response and the generated locale matches its source. All 68 save-state tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Notes tells users to add a title after the known missing-title rejection, keeps the unsaved text in the editor, and accepts a retry once the title is present.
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
