---
id: TASK-16667
title: Render Chat Markdown artifacts with the shared document preview (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The artifact panel currently presents saved Markdown documents as raw source. Reuse the document renderer and keep source editing and copying lossless.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Markdown documents use shared headings, inline code and responsive tables without nested artifact actions or remote image loads.
- [x] #2 Copy and the named source editor preserve exact Markdown, including after a revision.
- [x] #3 Code artifacts stay literal and failed previews retain readable source.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Existing MarkdownPreview handles document rendering and keeps artifact actions disabled. The pre-fix test found no heading. bunx vitest run --maxWorkers=2 CanvasRevisionsAndAnnotations ArtifactsPanel Markdown.surfaces TableBlock.semantics CodeBlock.artifacts passed 72 tests in 7 files. Chromium at 390 and 1280px used the panel, shared renderer and real store with both client themes. Verified heading level, inline code, stackable table, no recursive artifact action, no external image request even with that preference enabled and lossless edit, save and copy. Updated the stale-parent test to assert the failure directly after scoped TS exposed an existing union narrowing issue. Scoped TS, shared lint, strict TS, strict ratchet, copy lint and diff checks passed. Follow-up TASK-16668 covers edit focus. Chromium used a simulated clipboard. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Preview Markdown documents with the shared renderer and keep literal code, failed previews and editable source intact.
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
