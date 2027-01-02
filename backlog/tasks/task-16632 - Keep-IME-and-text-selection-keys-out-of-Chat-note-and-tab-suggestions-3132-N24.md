---
id: TASK-16632
title: Keep IME and text-selection keys out of Chat note and tab suggestions (#3132
  N24)
status: Done
labels:
- frontend
- chat
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Web Chat intercepts suggestion keys before the main form checks composition. Prevent selection and dismissal while composing even if the native key lacks the composing flag, and keep Shift+Arrow for text editing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A composition session neither moves nor selects nor dismisses note and browser tab suggestions, and regular interaction resumes on end.
- [x] #2 Verify Shift+Arrow, ordinary navigation and picker-specific keyboard behavior in both flows.
- [x] #3 Cancel pending note attachment when the draft changes, the picker closes or a composition starts, even for a late network response.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Uses the shared suggestion keyboard handler and existing request cancellation pattern. Six new tests initially failed. bunx vitest run --maxWorkers=2 ComposerTextarea useComposerCombobox useTabMentions note-mentions useComposerInput Playground.slash-commands.integration form.suggestions-combobox PlaygroundForm.openui-mode PlaygroundForm.pinned-fallback chat-notes-color-classes.guard passed 152 tests across 12 files. Local Chromium with real ComposerTextarea, simulated composition events, mocked tabs, note store and delayed network response verified both pickers at 390 px. The initial fixture assertion incorrectly counted the opening @ as a composition key. The corrected fixture confirmed only @ reached the parent before composition ended. Late selection preserved the new draft, and subsequent Tab selected the current note. Shared lint, strict and scoped TS, strict ratchet, copy lint and 11 tests and git diff --check passed. No Python changes for Bandit. Native OS input method and screen-reader sessions remain external.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep composition keys and text selection in the editor. Cancel outstanding note picks when the user edits, dismisses, blurs or starts composition so a late response cannot overwrite the draft.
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
