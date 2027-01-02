---
id: TASK-16616
title: Verify keyboard and accessible reading order across virtualized Chat turns
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Exercise N23 on the full WebUI with a history beyond the 100-block window. Verify actual focus, names and heading order from the skip link in both directions and fix gaps uncovered.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The rendered chat exposes an accessible skip target, named speaker and model articles with absolute positions, and nested Markdown headings.
- [x] #2 Keyboard navigation enters both ends of a long transcript and crosses virtual boundaries with focus visible, without intercepting editor shortcuts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing virtualizer retains one focused row by stable identity. Initial tests reproduced dropped article and action focus. bunx vitest run --maxWorkers=2 VirtualChatTimeline Playground.transcript-log.integration Message.heading-offset.integration Message.error-recovery.integration ChatReplyAnnouncer body.message-memo chat-notes-color-classes.guard.test.ts passed 230 tests across 9 files. WebUI ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'keyboard readers' passed 1 test at 390px with a synthetic 120-message transcript, heading levels, accessible names and preserved focus after scrolling. Shared lint, strict TS, strict ratchet, scoped TS, copy checks and diff checks passed. No Python changes. Browser assertions do not verify actual speech.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve keyboard focus on messages and actions when scrolling through long Chat histories and verify the reading order in Chromium.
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
