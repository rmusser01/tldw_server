---
id: TASK-16715
title: Use plain message counts and actions in Chat summary controls (#3132 Q14)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make English summary labels available to copy lint and explain which messages are included while the original chat remains readable.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use consistent labels from the inspector through the preview and inline summary.
- [x] #2 Provide singular and plural message counts, preserving token estimates, and mirror the English catalog.
- [x] #3 Check terminology automatically and exercise real translated controls in Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use existing translation catalogs and copy lint for Chat summary controls without changing the saved summary contract.
Red first for terminology lint and four UI tests. From apps/packages/ui, node --test scripts/check-chat-notes-copy.test.mjs passed 18 tests, node scripts/check-chat-notes-copy.mjs origin/dev passed, and ./node_modules/.bin/vitest run --maxWorkers=1 CompactionPreviewModal.test.tsx PlaygroundChat.search.integration.test.tsx PlaygroundConversationInspector chat-notes-color-classes.guard.test.ts passed 38 tests in 4 files. All 19 English summary and inspector entries match their extension mirrors. Playwright using compiled components and English catalogs in Chrome at 320 and 1440 px verified 1 and 3 earlier messages, singular and plural token estimates, applying, expanding and clearing the summary. Shared UI lint, scoped TS, strict TS, ratchet and diff checks passed. English only. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use message counts and clear actions for chat summaries, expose the English strings to CI and guard against internal turn terminology.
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
