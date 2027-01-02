---
id: TASK-16722
title: Report Chat summary save failures (#3132 Q14 N24)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give accessible feedback when applying or clearing a chat summary cannot be persisted.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explain save failures in plain localized copy for both actions.
- [x] #2 Suppress stale failures after switching chats or superseding a write.
- [x] #3 Verify with focused tests and browser checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses existing settings writes and notification primitives.
Vitest run --maxWorkers=1 useSummarySave.test.tsx CompactionPreviewModal.test.tsx PlaygroundChat.search.integration.test.tsx passed 15 tests. node --test scripts/check-chat-notes-copy.test.mjs passed 18, copy lint vs origin/dev clean. Chrome Playwright at 360px with injected rejected writes verified both alert messages, scope recovery and no raw errors. Updated listening checklist, VoiceOver and NVDA untested. node scripts/check-shared-hooks.mjs passed 7030 files, scoped UI tsc and strict frontend tsc passed, node scripts/check-strict-ts-ratchet.mjs passed 34 files. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Report summary save and clear failures with recovery steps only while the chat and operation are current.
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
