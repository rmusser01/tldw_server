---
id: TASK-16666
title: Keep Chat table artifacts readable in narrow panels (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening a Markdown table as an artifact loses the responsive labels and keyboard scroll region provided by the original table. Share the stackability logic and preserve source exports.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rectangular tables keep column labels, roles and headers, including unnamed headings, and reflow below 400px.
- [x] #2 Irregular tables remain horizontally scrollable by keyboard in a named region.
- [x] #3 Revision changes refresh labels and copying still uses the exact source CSV.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extracts existing Markdown table labeling and reflow logic into a shared UI hook without changing artifact data or exports. Two initial tests failed because the table lacked stackability and a named scroll region. bunx vitest run --maxWorkers=2 ArtifactsPanel TableBlock.semantics Markdown.surfaces CanvasRevisionsAndAnnotations chat-notes-color-classes.guard passed 75 tests across 7 files. Chromium tested the real panel and artifact store using the shared table CSS in both Tailwind themes. At 280 and 399px cells stacked without overflow, at 400px the grid returned. Headers, generated names and cell roles were preserved. After a revision with uneven rows, obsolete labels were absent and ArrowRight scrolled the focused region. Shared hooks, scoped TypeScript, strict TypeScript and ratchet, copy lint and diff checks passed. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Keep Markdown tables readable when opened as Chat artifacts. Stack ordinary rows in narrow panels and keep uneven tables keyboard-scrollable without changing copied CSV.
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
