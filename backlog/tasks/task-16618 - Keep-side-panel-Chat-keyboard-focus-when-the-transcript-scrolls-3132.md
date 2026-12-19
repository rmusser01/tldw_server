---
id: TASK-16618
title: Keep side panel Chat keyboard focus when the transcript scrolls (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The extension uses a separate virtualizer that can recycle the focused row. Share the WebUI retention behavior for focused messages and controls without carrying stale focus into another chat.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Side panel focus survives virtual scrolling and navigation to an offscreen neighbor.
- [x] #2 Only the intended chat retains its focused row, and virtualization and WebUI editor retention remain bounded.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both existing virtualizers share a row selection helper for editing and focus. Two side panel tests failed before implementation. bunx vitest run --maxWorkers=2 VirtualChatTimeline Playground.transcript-log.integration body.message-memo body.saved-reply-actions body.dynamic-ui-fallback sidepanel-chat.ownership sidepanel-chat.narrow-layout sidepanel-chat.open-server-chat-tabs chat-notes-color-classes.guard.test.ts passed 387 tests across 11 files. node /private/tmp/work618/browser.cjs passed six Chrome checks with the real SidePanelBody and virtualizer, synthetic rows and stubbed data sources at 320,390,768px using both client styles. Verified bounded rendering, navigation after scrolling, and release on a chat change. WebUI ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'keyboard readers|message view options stay' passed 2 tests. Shared lint, strict TS, strict ratchet, scoped TS, copy checks and git diff --check passed. No Python changes. Packaged extension and screen reader listening untested.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep side panel messages and controls focused across window changes without retaining an offscreen row from another chat.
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
