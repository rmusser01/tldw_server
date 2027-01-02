---
id: TASK-16887
title: Read Markdown tables consistently in Notes and Chat plain previews (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared preview currently requires leading pipes and three dashes, and splits wikilink aliases into cells. Match the shared renderer for compact GFM tables and preserve literal pipes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Handle tables without outer pipes and short alignment markers, omit separator rows and show cell boundaries in Notes and multiline Chat previews.
- [x] #2 Keep alias text, escaped pipes, inline code and prose intact, cover regressions and verify browser output.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing plain preview formatter. bunx vitest run --maxWorkers=2 plain-text-preview NoteSearchSnippet command-palette-content-providers NotesListPanel.nl04 NotesSidebar NotesDockPanel NotesGraphNotePreview Markdown.surfaces ChatSearch PlaygroundCompareCluster chat-notes-color-classes.guard.test.ts passed 231 tests after three red regressions. Chrome Playwright fixture with NotesListPanel and toChatTurnPreview verified compact table text and page widths at 320, 375, 768, 1024 and 1920 px. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No Python changes or live server.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Plain previews recognize compact table delimiters and show the same cell text as the shared renderer. Wikilink aliases stay within a cell. Escaped pipes, code and ordinary prose remain literal.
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
