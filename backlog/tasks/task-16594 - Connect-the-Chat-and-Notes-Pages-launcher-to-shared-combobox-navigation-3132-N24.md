---
id: TASK-16594
title: Connect the Chat and Notes Pages launcher to shared combobox navigation (#3132
  N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The page search input has no relationship to its active option. Dialog-level Enter also navigates away when a category or view toggle has focus.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both launcher views link the named search combobox to the active page and report empty results without stale references.
- [x] #2 Keep keyboard focus in search during navigation, preserve independent category and view controls, respect composition, and verify keyboard selection and dismissal in both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Applies the shared combobox hook and existing navigation and settings contracts. New tests first reproduced disconnected search, Enter interception and pointer-driven selection drift. bunx vitest run --maxWorkers=2 HeaderShortcuts header-shortcut ChatHeader useComposerCombobox ComposerTextarea NotesGraphToolbar WikilinkSuggestionList MentionsMenu SlashCommandMenu NoteMentionMenu MentionsDropdown chat-notes-color-classes.guard.test.ts passed 198 tests in 16 files. Playwright Chrome node /private/tmp/work594/browser.cjs verified both launcher views at 320, 375, 768, 1024 and 1920 px with WebUI and extension CSS, real page groups, MemoryRouter and simulated preferences. Checked active option visibility, category and view activation, empty results, route selection, Escape and focus return. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connect search and page options in both launcher views. Keep keyboard commands within search, respect text composition and preserve the highlighted page during scrolling. Place categories above results on narrow screens.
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
