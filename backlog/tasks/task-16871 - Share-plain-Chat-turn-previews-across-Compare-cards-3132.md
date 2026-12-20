---
id: TASK-16871
title: Share plain Chat turn previews across Compare cards (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Per-model threads and normalized comparison snippets currently expose raw Markdown and reasoning. Normalize previews before measuring visible text while preserving the original messages and diff inputs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Render per-model threads and normalized snippets with shared plain-text previews and handle long labels at narrow widths.
- [x] #2 Use visible content for preview budgets and leave full answers, comparison diffs and feature availability unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the shared turn preview utility and keeps diffs unchanged. bunx vitest run --maxWorkers=2 compare-normalized-preview compare-response-diff PlaygroundChat.normalized-preview PlaygroundChat.diff-preview PlaygroundChat.compare-contract PlaygroundChat.winner-copy PlaygroundChat.model-identity Playground.compare-hidden Playground.horizon0c-layout-a11y Playground.horizon0d-retire-pro-and-state chat-width.cross-surface plain-text-preview reasoning-final-answer NotesListPanel.nl04.rows NotesSidebar.collection-view NotesDockPanel.stage1.accessibility ServerChatRow.match-snippet chat-notes-color-classes.guard.test.ts passed 199 tests after two red regressions. Playwright Chrome at 320/375/768/1024/1920 with seeded Compare cards verified plain thread and normalized previews, sizing, diff toggle, per-model reply, original message and no overflow. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Compute the shared comparison budget once per cluster from visible answer characters and render plain per-model excerpts.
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
