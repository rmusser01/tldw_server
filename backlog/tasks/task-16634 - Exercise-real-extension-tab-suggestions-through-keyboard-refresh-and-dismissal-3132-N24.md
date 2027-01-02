---
id: TASK-16634
title: Exercise real extension tab suggestions through keyboard refresh and dismissal
  (#3132 N24)
status: Done
labels:
- frontend
- chat
- extension
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify the built Chromium extension against disposable browser tabs so stale choices, lost focus and incorrect listbox links cannot pass through component mocks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cover the full-page picker with actual tab closure and refresh without using a personal browser profile.
- [x] #2 Check side panel suggestion focus, active option linkage and dismissal against the same local browser fixture.
- [x] #3 Keep tab suggestions dismissed through focus return and reopen when the query or caret changes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared mention hook and isolated Chromium extension fixture. The old build failed to find the replacement tab. After refresh was fixed, Escape from Refresh left aria-controls attached. The new regression failed before the fix and passed afterward. bunx vitest run --maxWorkers=2 ComposerTextarea useComposerCombobox useTabMentions MentionsDropdown composer-menus.active-visibility useComposerInput Playground.slash-commands.integration form.suggestions-combobox PlaygroundForm.openui-mode PlaygroundForm.pinned-fallback chat-notes-color-classes.guard passed 154 tests in 13 files. bun run compile and bun run build:chrome:prod passed. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/chat-tab-suggestions.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed 2 tests. Repeated chat-tab-suggestions.spec.ts with caret reopening assertion and --repeat-each=2 passed both runs. Shared lint, strict and scoped TypeScript, strict ratchet, copy lint and 11 copy tests passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep the tab picker closed when focus returns to an unchanged mention. Cover refreshing real tabs, active option links, dismissal, draft preservation and caret reopening in the built extension.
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
