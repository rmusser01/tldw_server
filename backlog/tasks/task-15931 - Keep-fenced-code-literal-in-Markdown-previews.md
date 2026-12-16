---
id: TASK-15931
title: Keep fenced code literal in Markdown previews
status: Done
labels:
- frontend
- markdown
- accessibility
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- Docs/Design/2026-10-02-notes-chat-ux-review.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Continue the N26 Markdown parity work in GitHub #3132. The one-line note preview treats fenced code as prose and strips parts of the code that the shared renderer displays.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Plain-text previews preserve code punctuation while honoring matching fence delimiters and preview length.
- [x] #2 The same fixture verifies table, code, checklist, ordered list and math semantics in the Chat renderer and Notes preview.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Preserve literal code in the existing one-line preview utility and add coverage for the existing shared Markdown renderer.
The new cases reproduced missing header names and stripped Markdown-like code before the fix. All 122 focused Markdown and Notes tests, WebUI typecheck, and scoped ESLint passed. The shared UI typecheck reproduced the six existing diagnostics on dev. Bandit found no Python files in scope. Three-way verification and sample execution also passed with PR #3725.
Combined review added regressions for indented literal fences, spaces inside code strings, and deduplication of a repeated title. The Notes list and graph show the preserved whitespace within their existing preview bounds.
Combined Markdown PR: https://github.com/rmusser01/tldw_server/pull/4038
The dev refresh separates the Notes row prose fixture from a fenced SQL fixture. Ordinary prose still removes Markdown emphasis and expands wikilinks. The fenced fixture retains punctuation and its double space while omitting fence delimiters. The new row regression failed on clean dev and passed with the draft.
2026-12-13 PR #4038 review. Rebased on 8496e829d4 and compared an independent merge tree to preserve the Artifact renderer, Notes fixtures and prior verification notes. Two failing preview cases showed that a backtick in the opening info string left later prose in code mode. Preview a standalone code span literally and leave the next line in prose mode. Keep real tilde fences and backtick blocks literal. Verified 293 tests across 41 UI suites, frontend TypeScript, 15 task checks and task ID validation. ESLint had no errors and matched all three existing dev warnings. Bandit does not apply to these UI edits. ADR assessment after checking Docs/ADR/README.md is unchanged. The display-only preview follows existing rendering behavior.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
One-line Notes previews preserve literal fenced code, including code that resembles Markdown. A shared fixture checks table, code, checklist, list and math output across Chat and the Notes preview.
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
