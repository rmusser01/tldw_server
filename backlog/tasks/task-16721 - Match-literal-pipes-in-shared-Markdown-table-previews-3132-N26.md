---
id: TASK-16721
title: Match literal pipes in shared Markdown table previews (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Within Markdown table cells, a pipe in an inline code span is escaped in source but displayed as a literal pipe. Keep Chat and Notes excerpts aligned with the rendered table without changing standalone code.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Compare compact, document and message table cells with plain previews for escaped pipes
- [x] #2 Preserve non-table inline and fenced code and literal backslashes
- [x] #3 Verify a narrow rendered table and its matching preview
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Match the existing GFM table renderer in the shared display helper without changing the Markdown source or adding a dependency.
Shared UI vitest run --maxWorkers=1 Markdown.surfaces.test.tsx MarkdownPreview.test.tsx TableBlock.semantics.test.tsx Markdown.inline-code.test.tsx plain-text-preview.test.ts reproduced four mismatches before changes and passed all 146 tests after. Chrome Playwright node /private/tmp/verify721.cjs rendered the message, document preview and compact variants at 320, 399, 400, 401, 402 and 1024px with packaged CSS. All variants matched the plain excerpts and column labels, stacked at 399px container width and returned to table cells at 400px. Frontend node scripts/check-shared-hooks.mjs, tsc -p tsconfig.strict.json, node scripts/check-strict-ts-ratchet.mjs and scoped tsc --noEmit -p /private/tmp/probe721.json passed. No Python changes for Bandit or workflow changes requiring docs.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Honor GFM escaped pipes inside table code spans in Chat and Notes previews, keeping ordinary inline and fenced code literal.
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
