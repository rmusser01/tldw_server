---
id: TASK-16571
title: Reflow Markdown tables with blank headings and keep scrolling columns readable
  (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Shared tables with an empty header skip narrow reflow. Check the fixed-width fallback for overlapping values. Preserve actual headers and unmodified exports.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Use localized column numbers for missing headings in simple stacked tables and screen reader headers, including after updates, without altering CSV or rich header controls.
- [x] #2 Keep long values readable in scrolling tables and verify narrow and wide layouts, accessible structure and export in tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. The shared table renderer keeps the same native markup and export contract. Four red regression cases then bunx vitest run --maxWorkers=2 TableBlock Markdown.surfaces MarkdownPreview Markdown.inline Markdown.heading Markdown.code GeneratedAnswerCard render-purity.behavior ArtifactOriginAnchors plain-text-preview chat-notes-color-classes.guard.test.ts passed 163 tests across 13 files. Playwright Chrome rendered real Markdown tables in message, compact and document variants with fixture settings and stores. 54 checks across 320, 360, 401, 402, 768 and 1440 px covered empty, plain and linked headings, long values and keyboard focus. The 401 and 402 px fixtures give 399 and 400 px reading widths. Compatibility mode still renders separate HTML and needs follow-up. No live server. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 6 tests, and diff checks passed. Bandit not applicable to frontend files.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Give blank Markdown column headings localized names and stack their values on narrow panels without altering CSV. Let horizontal tables size columns to avoid overlapping values.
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
