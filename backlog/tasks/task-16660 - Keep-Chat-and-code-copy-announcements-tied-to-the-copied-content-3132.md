---
id: TASK-16660
title: Keep Chat and code copy announcements tied to the copied content (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A reused code toolbar or message row can announce clipboard results for replaced content. Use the shared source guard without forcing a second render on each streamed update.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Code and message controls drop obsolete results on content or row changes, including late clipboard completions.
- [x] #2 The current source can be copied again with keyboard focus retained and normal feedback preserved.
- [x] #3 Idle clipboard feedback adds no duplicate renders during streaming.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the existing clipboard feedback API and message identity. Four regression cases failed before the fix. bunx vitest run --maxWorkers=2 useCopyFeedback CompactMessage.copy-feedback Message.loaded-server-chat-knowledge.integration CodeBlockToolbar CodeBlock.artifacts Message.memoization MermaidDiagramBlock MermaidPreviewDialog TableBlock.semantics passed 160 tests in 9 files. Chromium checked compact and full code controls at 390 and 1280px for keyboard retry, focus, exact writes and late success and failure. Scoped TypeScript, shared hooks, strict TypeScript, strict ratchet, Chat and Notes copy lint and diff checks passed. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Clear feedback on changed content, invalidate stale writes and avoid resetting idle feedback while streaming.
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
