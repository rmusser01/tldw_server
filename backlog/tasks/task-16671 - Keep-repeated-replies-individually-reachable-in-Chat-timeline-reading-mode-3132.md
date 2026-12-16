---
id: TASK-16671
title: Keep repeated replies individually reachable in Chat timeline reading mode
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Text and depth alone collapse replies with distinct authors, models or repeated turns. Keep keyboard reading positions, search and message action targets aligned while retaining shared branch history.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Same-text replies within a chat keep distinct positions, action targets and search results.
- [x] #2 Shared branch copies still merge by occurrence, with distinct roles, names or models kept separate.
- [x] #3 Keyboard navigation and headings identify each reply when the transcript is filtered.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects grouping in the existing in-memory timeline, without changing message storage or APIs. Two new regressions reproduced before the fix. In apps/packages/ui, bunx vitest run --maxWorkers=2 TimelineTranscript.test TimelineToolbar.focus TimelineModal.product-state timeline.search StoredChatTranscript.test chat-model-label.test passed 50 tests in 6 files. Playwright Chromium at 390 and 1280px used the real timeline builder, search, transcript and message actions with synthetic storage, stubbed translations and plain message rendering. Alt+ArrowUp entered the filtered last reply, moved to the second identical reply and Branch emitted the selected history and the second reply ID m3. Passed node scripts/check-chat-notes-copy.mjs origin/dev, scoped tsc -p /private/tmp/work671/tsconfig.json, frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and git diff --check. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preserve repeated turns and distinct speakers and models in timeline reading order, search and actions. Match branch copies by occurrence and keep the current history identified.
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
