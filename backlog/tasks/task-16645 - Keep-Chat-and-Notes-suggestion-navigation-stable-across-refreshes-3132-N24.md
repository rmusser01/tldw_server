---
id: TASK-16645
title: Keep Chat and Notes suggestion navigation stable across refreshes (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Browser tab suggestions reset on refresh and Graph search can silently reactivate a removed choice or consume composing and modified keys. Share navigation logic and keep keyboard state aligned with visible results.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Keep the active tab by identity across equivalent refreshes and reorderings, with a fresh choice on a new query or dismissal.
- [x] #2 Notes Graph ignores composing and modified keys, tracks reordered results, and retires removed choices. Verify both surfaces with keyboard regression tests.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing suggestion IDs, listbox associations and browser refresh status. Red tests reproduced a lost tab selection, stale Graph choice, and modified key interception. bunx vitest run --maxWorkers=2 ComposerTextarea useComposerCombobox useTabMentions MentionsDropdown composer-menus.active-visibility useComposerInput Playground.slash-commands.integration form.suggestions-combobox NotesGraphCanvas.graph-view NotesGraphToolbar.i18n NotesGraphWorkspace.permission NotesGraphWorkspace.view-mode chat-notes-color-classes.guard passed 172 tests in 15 files. Reran all 14 ComposerTextarea.idle-collapse tests after moving the highlighted tab to a distinct index in the fixture. bun run compile and bun run build:chrome:prod passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/chat-tab-suggestions.spec.ts --workers=1 --retries=0 --repeat-each=2 passed twice against an isolated local fixture including real tab refresh and closure. Chrome with the actual Graph toolbar at 390 and 1280px verified focus, simulated composition, Shift+ArrowUp, reorder, removal and explicit selection. No manual screen reader listening. Scoped and strict TypeScript, 25-file strict ratchet, shared UI lint on 7013 files and git diff --check passed. Direct ESLint also reported the existing ComposerTextarea any baseline and unused isProMode prop. Tightened the side panel file and function ceilings by seven lines each. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Remember explicit choices by ID across refreshed results for the same query in both Chat composers and Notes Graph. Retire removed choices, preserve Tab access to Refresh, and leave modified and composing Graph keys with the input.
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
