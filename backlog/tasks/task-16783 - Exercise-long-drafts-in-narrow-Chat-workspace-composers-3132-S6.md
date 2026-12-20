---
id: TASK-16783
title: Exercise long drafts in narrow Chat workspace composers (#3132 S6)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Verify the N12 prerequisite with the shared workspace trials enabled. Exercise long multiline and unbroken text at phone widths in WebUI and both extension Chat surfaces, including keyboard return from tools.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Check draft integrity, wrapping, visible input and Send at 320 and 390 CSS pixels.
- [x] #2 Exercise keyboard tool disclosure and return where available on each surface and fix any focus or reflow regression.
- [x] #3 Run the packaged and WebUI scenarios and document their scope.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Exercise existing Chat controls under the five default-off trials without changing the three-zone layout in ADR-151.
Reproduced Casual Send clipping in packaged Chromium at 390 px. A fractional-height fixture reported 352 instead of 361 with bottom inset. After preserving fractional row bounds, a second failure showed only 2% of Send visible. All four browser probes showed the resize observer still watching detached controls. Moved the tab key up to the dock. Rebuilt and verified the live row in four openings. From apps/packages/ui, vitest run --maxWorkers=1 useComposerDockHeight sidepanel-composer-share routes/__tests__/sidepanel-chat. passed 371. From apps/extension, bun run build:chrome:prod and playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 passed 10. WebUI workspace-trials.spec.ts -g 'long draft' passed 1. Shared hooks, scoped UI TS, strict tsc and ratchet, helper strict TS, WebUI typecheck and spec ESLint passed. Seven existing extension fixture diagnostics match HEAD. No Python for Bandit. Device keyboard, screen reader listening and participant review pending.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep Send visible as the side panel composer wraps by observing the active tab’s form and rounding up the essential rows with bottom padding. Cover long drafts and keyboard return from Tools in Chromium.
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
