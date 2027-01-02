---
id: TASK-16695
title: Check full-page extension Chat reading order and settled Markdown (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify the installed full-page client alongside the bundled panel. Check navigation through a saved transcript and heading levels after a stopped stream and successful follow-up.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise both packaged clients with 120 saved turns, role and model headings, retained focus and no replayed completion cue.
- [x] #2 Confirm a stopped stream stays silent, a subsequent Markdown reply exposes nested headings and one completion cue, and composer focus and text survive.
- [x] #3 Document browser coverage separately from native reader listening and verify packaged checks and test types.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Playwright full-page investigation: Expected substring Follow-up opening, received stopped transcript. Locator /^Send$/ failed with element(s) not found. Send message enabled still left the stopped transcript with This saved chat is still loading. Reviewed history-selection.ts, usePlaygroundSubmit and saved-reply-actions. Synchronize with saved history availability instead of composer input readiness.
ADR required: no. Extends an existing packaged smoke test without changing application architecture. Retry availability alone preceded history selection. The saved delta included trailing whitespace and the cursor moved from empty to after_message. Wait for the matching saved selection before the follow-up. Immediate submission during that transition remains outside this test. In apps/extension after bun run build:chrome:prod, TLDW_E2E_EXTENSION_HEADLESS=1 TLDW_E2E_SKIP_EXTENSION_BUILD=1 ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed 6/6 with the loopback fixture, plus 2/2 full-page stream repeats. Scoped tsc --noEmit -p /private/tmp/scoped-685.json passed. Frontend check-shared-hooks.mjs, tsc -p tsconfig.strict.json and check-strict-ts-ratchet.mjs passed. No participant trial. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Extended keyboard checks over 120 turns in both extension views and verified a stopped stream stays silent before a single completion cue, nested reply headings and retained draft focus. Documented native listening separately.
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
