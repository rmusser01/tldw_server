---
id: TASK-16619
title: Exercise the Chat reading model in the built Chromium side panel (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prove transcript navigation on the extension entry point with real message components, browser focus and a local test history. Fix packaged-client differences exposed by the smoke test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Build and load the Chrome MV3 extension and exercise the side panel through Playwright without skips.
- [x] #2 Check the skip link, keyboard focus, position, reply outline and composer isolation with real rendered messages.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing MV3 build and fixture. Initial skip-link assertion failed on an empty chat with legacy tab storage. Now uses the panel open-history event. Fixed existing TS2769 on mixed worker and page targets. In apps/extension, bun run build:chrome:prod succeeded and ./node_modules/.bin/playwright test tests/e2e/sidepanel-chat-reading.spec.ts tests/e2e/sidepanel-bundle-smoke.spec.ts --workers=1 --retries=0 passed 2/2. Chromium tab with packaged side panel and fixture server, unrelated unread-count fixture 404. Native dock and live screen reader listening untested. Shared lint, project-aware scoped TypeScript, strict tsc and ratchet, 387 focused Vitest tests and 10 copy checks passed. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Exercise real side panel message rows at 390px with 120 saved messages, including skip navigation, focus across virtualization, reply headings and draft preservation. Link the test from the release checklist.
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
