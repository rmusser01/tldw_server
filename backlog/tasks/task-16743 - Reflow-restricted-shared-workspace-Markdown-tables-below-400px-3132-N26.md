---
id: TASK-16743
title: Reflow restricted shared workspace Markdown tables below 400px (#3132 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Use the inert reflow hook and existing table container rules in shared messages, quotes and source previews while preserving the renderer isolation boundary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preserve accessible table structure and pair narrow values with header labels.
- [x] #2 Keep interactive headers usable and compact citations free of nested tab stops.
- [x] #3 Verify the restricted renderer dependency tree, browser breakpoint and safe behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuse the DOM-only useTableReflow hook and container styles without importing TableBlock, stores or executable Markdown. Extend the isolation test to cover the hook and its imports.
Red tests reproduced missing stack labels and scroll region. Used the shared test i18n instance for interpolated column names. From apps/packages/ui, ./node_modules/.bin/vitest run --maxWorkers=2 chat-notes-color-classes.guard.test SharedResearchWorkspace. shared-research-workspace-reducer.test SharedWorkspaceChatPane.render-cap SharedWorkspaceSafeMarkdown.test TableBlock.semantics.test ChatTranscriptLog StoredChatTranscript QuickChatHelper.test TimelineTranscript.test passed 142 tests. node /private/tmp/check743.cjs ran Chromium with real restricted Markdown and the shared table CSS under both client Tailwind configurations. Eight checks passed at 280/399px stacked and 400/650px tabular, including column labels, 400-character value wrapping, interactive header fallback, citation tab order and user message sizing. Shared UI lint, strict tsc and ratchet, scoped UI tsc and git diff --cached --check passed. No Python for Bandit or separate docs needed. Synthetic data only, no native speech test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Use shared table labels and container reflow in restricted shared chat and source previews. Keep interactive headers visible and citation buttons free of nested focus targets. Check imports of the reflow hook as part of the renderer isolation guard.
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
