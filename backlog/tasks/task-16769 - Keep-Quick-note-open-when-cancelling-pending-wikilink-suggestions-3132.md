---
id: TASK-16769
title: Keep Quick note open when cancelling pending wikilink suggestions (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A first Escape while title lookup is pending can open the unsaved-notes dialog. Modified Escape also reaches the dock close handler. Keep keyboard cancellation local to the active lookup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain Escape cancels pending or visible suggestions without changing the draft, and late results stay dismissed.
- [x] #2 Modified and composing Escape never close Quick note. A subsequent plain Escape can close it normally.
- [x] #3 Verify real keyboard behavior and run frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the existing dock operation lifecycle and shared suggestion key handling.
Two tests failed before the fix, covering Escape during lookup and modified Escape. Vitest run NotesDockPanel useComposerCombobox chat-notes-color-classes.guard passed 105 tests across nine files. Reran NotesDockPanel.stage1.accessibility after adding completed-empty coverage, all 14 passed. Playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium -g 'Quick note cancels' --workers=1 --retries=0 passed. Scoped UI tsc, shared UI lint (7035 files), strict TypeScript, strict ratchet and git diff --check passed. No Python for Bandit. Native listening remains separate.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Cancel pending Quick note title lookups with Escape and discard late results. Modified and composing Escape leave the dock alone. After dismissal or an empty result, plain Escape reaches the normal close flow.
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
