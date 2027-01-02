---
id: TASK-16595
title: Expose active Chat and Notes command palette results through the shared combobox
  (#3132 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keyboard and screen-reader users need to track commands as asynchronous Chat and Notes results arrive, without tabbing through every option.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Associate search with the selected result across asynchronous updates and empty states. Keep status messages outside the options.
- [x] #2 Keep focus in search, ignore composing Enter, and verify keyboard activation, scrolling and dismissal.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stopped the smoke-test approach after three attempts. First page.goto: Timeout 30000ms exceeded compiling /chat. After using /chat as readiness and again after waiting for the composer and entering a draft, getByRole('dialog', { name: 'Search commands' }) timed out after 30000ms with element(s) not found. The draft survived. Investigate initial host mount using React StrictMode and the existing ownership tests before further browser verification.
ADR required: no. Reuses the shared combobox and existing host focus ownership. The StrictMode test reproduced the first-open failure. Host requests now retire with the host rather than the lazy child effect replay. bunx vitest run --maxWorkers=2 CommandPalette command-palette usePromptPaletteCommands useComposerCombobox useKeyboardShortcuts useModelSelectorOpenRequests chat-notes-color-classes.guard.test.ts passed 156 tests. WebUI bunx vitest run --maxWorkers=2 Layout.command-palette.integration OptionIndex.loader-focus.integration passed 27. TLDW_WEB_URL=http://localhost:18195/chat TLDW_WEB_CMD='bun run dev:webpack -- -p 18195 -H 127.0.0.1' ./node_modules/.bin/playwright test e2e/smoke/stage4-accessibility-controls.spec.ts --project=chromium --grep 'header search trigger' passed 1 test with stubbed APIs. Chrome node /private/tmp/work595/browser.cjs passed 10 cases from 320 to 1920 px using simulated providers and real palette navigation for both clients. Shared and scoped WebUI lint, strict and scoped TypeScript using each suite's router and storage aliases, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connect palette search to grouped options, keep the selected command stable through asynchronous results, and protect IME input and focus return. Fix Strict Mode cancelling the first open and prune two stale lint suppressions.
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
