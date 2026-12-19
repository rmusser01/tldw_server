---
id: TASK-16670
title: Use streamed reply models in Quick Chat and Selection Side-Chat (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both auxiliary transcripts retain the requested model even when reply frames identify a different model. Use the existing stream callback and shared label policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Quick Chat retains reported model information including interrupted replies and metadata after text.
- [x] #2 Selection Side-Chat updates the turn heading and article from response frames without changing focus or text.
- [x] #3 Resolved models outrank generic frames, placeholders are omitted and docs and older replies retain their fallbacks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing chat stream callbacks and in-memory reply metadata suffice without a protocol or persistence change. Five failing cases reproduced before the fix. In apps/packages/ui, bunx vitest run --maxWorkers=2 Playground.horizon1e-selection-sidechat useQuickChat chat-model-label.test StoredChatTranscript.test TimelineTranscript.test Message.error-recovery.integration TldwChat.tool-progress QuickChatTranscript.test PlaygroundSelectionSideChat.reading passed 231 tests in 11 files. Isolated Playwright Chromium at 390 and 1280px verified the real Selection Side-Chat with simulated streaming, translation, storage and Markdown rendering. The focused assistant heading and article changed from Assistant to actual after text, ignored a later requested model frame, preserved text and navigated back to the question via Alt+ArrowUp. Passed node --test scripts/check-chat-notes-copy.test.mjs (15), bunx vitest run chat-notes-color-classes.guard.test.ts (18), node scripts/check-chat-notes-copy.mjs origin/dev, scoped tsc -p /private/tmp/work670/tsconfig.json, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Quick Chat and Selection Side-Chat track the answering model across stream frames, ignore stale callbacks and omit automatic and unknown model placeholders from headings.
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
