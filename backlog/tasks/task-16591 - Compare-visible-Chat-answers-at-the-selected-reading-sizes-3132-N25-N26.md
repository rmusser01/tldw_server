---
id: TASK-16591
title: Compare visible Chat answers at the selected reading sizes (#3132 N25 N26)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Diff highlights operate on raw responses including hidden reasoning, while the chosen answer and comparison excerpts ignore Chat reading sizes. Compare visible answers and keep navigation and source data intact.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Omit completed and unfinished reasoning from comparison counts and highlights. Preserve meaningful differences late in long answers and clip safely.
- [x] #2 Chosen answer, normalized text, difference highlights and thread excerpts honor role sizes. Verify multi-model behavior, controls, Markdown and wrapping in both clients.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses Chat reading preferences and the shared reasoning filter without changing stored replies or selection state. Three red tests reproduced reasoning in highlights and overlap counts, and a split emoji. bunx vitest run --maxWorkers=2 PlaygroundCompareCluster PlaygroundChat.compare PlaygroundChat.winner-copy PlaygroundChat.normalized-preview PlaygroundChat.diff-preview PlaygroundChat.model-identity compare-response-diff compare-normalized-preview reasoning-final-answer plain-text-preview Markdown.surfaces message-size.test.ts chat-notes-color-classes.guard.test.ts passed 170 tests across 13 files. Playwright Chrome node /private/tmp/work591/browser.cjs passed 10 cases with simulated model responses, preferences and stubbed message cards using both clients' styles at 320, 375, 768, 1024 and 1920px. Checked diff and preview keyboard toggles, hidden reasoning, intact source, focused reading sizes at 14/20px, 20/14px and 17px custom, 13px controls, full Markdown and page width. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Chat Compare now filters hidden reasoning before computing overlap and highlights. Chosen answers, normalized previews, diffs and per-model thread excerpts follow the selected reading sizes.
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
