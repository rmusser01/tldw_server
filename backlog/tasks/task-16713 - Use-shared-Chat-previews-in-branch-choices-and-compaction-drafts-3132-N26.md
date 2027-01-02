---
id: TASK-16713
title: Use shared Chat previews in branch choices and compaction drafts (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Replace raw message slicing in branch choices and generated compaction summaries with visible chat text. Preserve supplied summaries, user edits and original message identity.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Generate bounded multiline draft excerpts without assistant reasoning or internal error records.
- [x] #2 Preserve saved and edited summaries, original branch indices and compaction boundaries.
- [x] #3 Verify branch and summary text including Markdown and Unicode in component tests and Chrome.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Use the existing role-aware preview utility, preserving the compaction payload and branch selection contracts.
Two regression tests initially failed on raw Markdown and Unicode clipping. A separate check reproduced unfiltered assistant reasoning with legacy bot roles. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=1 CompactionPreviewModal.test.tsx ConversationBranching.integration.test.tsx plain-text-preview.test.ts Markdown.surfaces.test.tsx chat-notes-color-classes.guard.test.ts passed 136 tests in 5 files. Playwright in Chrome at 320 and 1440 px verified compiled components with English catalogs, generated drafts, edited summary on rerender, applied message boundary and branch index. Shared lint, scoped TypeScript, strict TypeScript, strict ratchet and git diff --check passed. No Python for Bandit. No native screen reader session.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Generate drafts and branch choices with the shared role-aware preview helper. Preserve original message indices and saved summaries and keep edits when the same messages refresh.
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
