---
id: TASK-16872
title: Render the full chosen Compare answer with shared Chat Markdown (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The chosen answer repeats raw markup and reasoning. Use the shared compact renderer while preserving full content and transcript heading order.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show the full chosen answer with shared Markdown, nested headings and no hidden reasoning.
- [x] #2 Keep selection, source messages, diffing and feature availability unchanged.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses shared compact Markdown with nested headings and reasoning removal. bunx vitest run --maxWorkers=2 PlaygroundCompareCluster.chosen Markdown.heading-outline Markdown.surfaces compare-normalized-preview compare-response-diff PlaygroundChat.normalized-preview PlaygroundChat.diff-preview PlaygroundChat.compare-contract PlaygroundChat.winner-copy PlaygroundChat.model-identity Playground.compare-hidden Playground.horizon0c-layout-a11y Playground.horizon0d-retire-pro-and-state chat-width.cross-surface plain-text-preview reasoning-final-answer NotesListPanel.nl04.rows NotesSidebar.collection-view NotesDockPanel.stage1.accessibility ServerChatRow.match-snippet chat-notes-color-classes.guard.test.ts passed 212 tests after a red regression. Playwright Chrome at 320/375/768/1024/1920 with a seeded Compare cluster verified nested h3, inline code, complete long text, original message, hidden reasoning and no overflow. Fixed the typed test fixture and reduced the obsolete ESLint allowance by one. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python or documentation changes needed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Show the complete chosen answer with shared Chat Markdown and no duplicate artifact actions.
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
