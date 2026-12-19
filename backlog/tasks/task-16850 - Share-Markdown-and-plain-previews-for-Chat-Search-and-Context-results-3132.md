---
id: TASK-16850
title: Share Markdown and plain previews for Chat Search and Context results (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Search result rows currently cut raw Markdown at 240 code units and the preview dialog shows syntax. Apply N26 to single and batch results without changing source actions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show bounded plain multiline excerpts preserving code and highlighted terms. Keep raw text for copying, pinning, asking and insertion.
- [x] #2 Use shared Markdown in the preview with external images disabled, and keep result actions reachable at narrow widths.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses MarkdownPreview and the plain preview utility. bunx vitest run --maxWorkers=2 components/Knowledge/ plain-text-preview.test.ts RagSearchBar.test.tsx MarkdownPreview.test.tsx Markdown.surfaces.test.tsx NotesDockPanel.stage1.accessibility.test.tsx passed 182 tests in 20 files after red tests for multiline matches, action wrapping and Unicode clipping. Playwright Chrome mounted the three result cards and shared preview at 320/375/768/1024/1920px with fixture results. Verified highlighted matches, action fit, raw pin content, headings, emphasis and blocked remote images with external image preference enabled. Shared UI lint, strict TS, scoped TS, strict ratchet, copy lint plus five tests and git diff --check passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Render search and pinned snippets as bounded multiline plain text, use shared document previews and wrap actions in the Chat Knowledge panel and legacy search.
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
