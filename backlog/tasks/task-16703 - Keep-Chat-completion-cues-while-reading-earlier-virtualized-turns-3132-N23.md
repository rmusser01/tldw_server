---
id: TASK-16703
title: Keep Chat completion cues while reading earlier virtualized turns (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The message component owns the settled-reply cue. Virtual scrolling can unmount it before completion on long chats. Preserve the active reply without moving keyboard focus or mounting the entire log.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify a settled reply produces exactly one completion while reading an earlier turn in a long transcript.
- [x] #2 Cover both virtualizers, including cleanup, and keep keyboard focus and virtualization intact.
- [x] #3 Verify browser behavior and shared frontend gates and document listening limitations.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the two virtualizers and existing announcement lifetime. WebUI and previous packaged side panel each emitted zero completion cues while the reader was at the first turn. Both virtualizer tests failed to find the offscreen reply before the fix.
Packaged full-page check reproduced a second failure. Alt+Up focused the newly mounted reply after the cue but toBeInViewport reported viewport ratio 0. The screenshot showed the previous reply and user question. Reviewed the existing search alignment in Playground, VirtualChatTimeline lifecycle tests and the side panel scrollToIndex path. Recheck the newly focused element after virtual row measurement and keep subsequent navigation authoritative.
Stopped after the original full-page failure, one frame correction and a React layout effect all left the paragraph at viewport ratio 0. The first frame ran before the measured transcript grew from 19876 to 20199px. The layout-effect approach depends on the lifetime of the navigation ref during a key refresh. Re-examine using the virtualizer measurement source instead of scheduling another scroll by time.
The transform mutation preceded focus, but Chromium shifted the article 323 px after focus. Observing actual transcript size catches that shift without timing assumptions. Verified in apps/packages/ui with vitest run --maxWorkers=1 VirtualChatTimeline body.message-memo.test.tsx ChatReplyAnnouncer.test.tsx Playground.transcript-log.integration.test.tsx Message.error-recovery.integration.test.tsx (217 passed), plus chat-notes-color-classes.guard.test.ts (23 passed). WebUI playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --workers=1 -g 'reading earlier|only a settled|keyboard readers' (3 passed). Extension bun run build:chrome:prod and headless playwright test tests/e2e/sidepanel-chat-reading.spec.ts --workers=1 --retries=0 (6 passed). Copy lint against origin/dev and 16 copy tests passed. Shared hooks lint, strict TS, strict ratchet, extension compile and scoped TypeScript passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Retain the active reply through the announcement window while reading earlier turns. Keep the keyboard destination visible after late measurement unless focus or scrolling has moved on.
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
