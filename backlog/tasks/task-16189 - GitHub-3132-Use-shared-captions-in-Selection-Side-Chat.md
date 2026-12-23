---
id: TASK-16189
title: 'GitHub #3132: Use shared captions in Selection Side-Chat'
status: Done
labels:
- frontend
- accessibility
- github-3132
references:
- https://github.com/rmusser01/tldw_server/issues/3132
- https://github.com/rmusser01/tldw_server/pull/4606
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete the N25 typography migration for the Selection Side-Chat workbench panel. Apply the shared caption scale to selection context, suggested questions, speaker labels, and the composer. Keep long passages and reply text within the narrow panel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Selection Side-Chat uses the shared 12 px caption size for text labels, suggestions, and its composer.
- [x] #2 Long quoted or generated text wraps and the question field fits beside the Send control on a narrow viewport.
- [x] #3 Keyboard submission and saving a streamed reply to Notes succeed with the original selection provenance.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This is a presentation change within the Chat workbench (Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md) and the existing history selection boundary (Docs/ADR/049-chat-history-selection-ownership.md).

Based on remote dev at 6aa66903be. The caption regression failed before the change. All 14 focused tests passed across four suites. Chromium checked the 12 px captions, long excerpt and reply wrapping, Send target size, and keyboard send, save to Notes, and discard at 320 px and 900 px in both themes using an isolated fake stream. Scoped ESLint and whitespace checks passed. Shared UI TypeScript reported the same 32 diagnostics as dev. Bandit found no Python files in scope. The overlap with #3071 is in a separate type-annotation hunk and the Side-Chat file merges cleanly.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->
