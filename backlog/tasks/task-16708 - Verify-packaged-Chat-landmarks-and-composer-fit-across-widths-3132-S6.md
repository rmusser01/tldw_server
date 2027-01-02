---
id: TASK-16708
title: Verify packaged Chat landmarks and composer fit across widths (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Cover responsive Chat landmarks and horizontal fit in extension reading flows in light and dark mode.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One main landmark and one top-level heading on both Chat surfaces.
- [x] #2 Check page and composer fit at 320 and 390 px and across desktop widths on the full page.
- [x] #3 Verify keyboard reading in both themes in packaged Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing packaged Chat keyboard checks with the same landmark and reflow expectations as the WebUI.
Built with bun run build:chrome:prod. First run passed 5 of 6, with full-page dark Chat remaining on New Chat before Skip to messages appeared. Set the phone size before reloading and wait for the mobile sidebar control before opening saved history. TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed all 6. Both themes at 320 and 390 px and full page at 768, 1024, 1440 and 1920 px. bun run compile, scoped tsc --noEmit and git diff --check passed. Test-only change. No Python for Bandit. Native screen-reader listening and participant feedback remain external.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Verify one main and one level-one heading plus page and composer fit in long packaged Chat sessions across widths and themes.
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
