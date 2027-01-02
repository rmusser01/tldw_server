---
id: TASK-16797
title: Keep extension workspace routes intact when following keyboard skip links (#3132
  S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extension Notes and Chat use hash routes. Verify that skipping to the main content, editor, list or chat moves focus without replacing the saved item address. Cover Notes layout and focus recovery at trial widths in both themes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce skip-link navigation on saved extension Notes and Chat and protect both address and focus.
- [x] #2 Verify extension Notes landmarks, horizontal fit and keyboard focus recovery in both themes at all six specified widths.
- [x] #3 Run the packaged and WebUI browser scenarios and relevant unit, type and lint checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve existing route ownership and keyboard semantics under ADR-142 and ADR-151.
Before the fix Chromium failed all four new saved-route checks and Vitest showed #notes-list-region replacing #/notes?note=coast. Afterward apps/packages/ui node_modules/.bin/vitest run --maxWorkers=1 Layout.shell-overrides NotesManagerPage.stage19.accessibility-skip-links chat-notes-color-classes.guard passed 71. From apps/extension, bun run build:chrome:prod then TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/notes-ux.spec.ts tests/e2e/sidepanel-chat-reading.spec.ts --grep 'workspace trials|keeps saved item|skip links preserve' --workers=1 --retries=0 passed 7. From apps/tldw-frontend, ./node_modules/.bin/playwright test e2e/smoke/workspace-trials.spec.ts --project=chromium --workers=1 --retries=0 -g 'workspace landmarks|keeps saved item' passed 6. Both used local fixtures. Copy tests passed 24 and copy guard passed. Shared lint, strict project and ratchet, standalone strict helper check, extension compile and WebUI typecheck passed after narrowing the test themes with as const. No Python changes for Bandit. Native screen reader listening and participant trials remain open.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared focus handling for the extension main link and preserve hash routes when Notes opens its list or editor. Exercise saved Chat and Notes and verify layout at six widths in both themes.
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
