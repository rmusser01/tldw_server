---
id: TASK-16378
title: Use the shared combobox for extension Chat tab mentions
status: Done
labels:
- frontend
- accessibility
- extension
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
- https://github.com/rmusser01/tldw_server/pull/4192
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the remaining browser-tab suggestion integration for N24 in GitHub #3132. The full-page extension textarea should announce and navigate the same hostname groups the popup renders.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The textarea controls the browser-tab listbox and its active option with the shared suggestion semantics.
- [x] #2 Arrow keys, Enter, and Escape work from the textbox. Popup controls remain reachable without activating options and keep focus behavior predictable.
- [x] #3 Empty results, selection reset, and slash and note suggestions remain usable.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This moves an existing picker onto useComposerCombobox with its current tab and draft ownership. Plan: reproduce missing active option IDs and document-level key interception, connect grouped options and keyboard state, then verify the extension entry point and commit.
Verification. The three focused regressions failed on the previous popup: missing textarea linkage, controls inside the listbox, and listbox markup with no options. All 31 tests across eight focused files passed, including grouped selection, focus return, empty and composing input, slash priority, pointer selection, scrolling, and extension tab runtime. WebUI typecheck and extension compile passed. Shared UI typecheck matched the 12 dev diagnostics. Scoped ESLint has no errors and four fewer existing warnings, with seven unrelated warnings remaining. Bandit found no Python files in the touched scope. No user documentation changes were needed for the existing picker.
Renumbered from TASK-15983 because the concurrently opened PR #4190 reserved that ID.
Rebased #4192 onto dd0e3bb636. Renumbered from TASK-15990 because dev uses that ID for another task. New ID TASK-16378. Reviewed keyboard selection and tab grouping. Three height regressions also occurred on the base. Updated stale Pro-mode test values to the 40px idle and 44px active heights introduced in 3840296e8c. All 20 tests and scoped ESLint passed. No Python code changed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Full-page extension Chat uses the shared textarea suggestion semantics for browser tabs. The highlighted option follows visible hostname order, and Refresh and Close keep native button behavior outside the option list.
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
