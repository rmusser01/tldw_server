---
id: TASK-16646
title: Preserve multi-backtick code spans in shared Chat and Notes previews (#3132
  N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Double-backtick spans can leak delimiters and strip literal Markdown. The escape range can also corrupt user-supplied private-use glyphs. Keep code recognizable in one-line previews.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Handle equal-length backtick runs, embedded shorter runs, escaped delimiters and unmatched runs in preview and search contexts without interpreting code as markup.
- [x] #2 Preserve user private-use glyphs and table cell boundaries. Keep scanning bounded and verify rendered snippets.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the bounded shared preview formatter without changing rendering contracts. Ten failures reproduced in preview, Markdown and Notes search tests before implementation. bunx vitest run --maxWorkers=2 plain-text-preview Markdown.surfaces MarkdownPreview NotesListPanel.nl07.search-snippet NotesDockPanel.stage1.accessibility NotesSidebar NotesListPanel.nl04 ServerChatList.history-ux LocalChatList command-palette-content-providers chat-notes-color-classes.guard passed 284 tests across 22 files including the 1.6M-character fixture, rendered Markdown comparison, Notes Dock, sidebar and highlighted snippet cases. Playwright Chrome at 320 and 1280px checked actual NoteSearchSnippet and four preview functions with synthetic data. All five outputs agreed, only FAISS was marked and no HTML element was inserted for the literal tag. Shared lint across 7013 files, scoped and strict TypeScript, strict ratchet and diff checks passed. Targeted ESLint reported only the pre-existing explicit-any fixture warning on line 40 of the Notes snippet test. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Pair backtick runs by width and shield literal code before formatting prose. Allocate temporary markers around user-supplied glyphs so snippets can safely format and highlight text containing private-use characters.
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
