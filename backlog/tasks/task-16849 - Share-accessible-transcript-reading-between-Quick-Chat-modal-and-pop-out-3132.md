---
id: TASK-16849
title: Share accessible transcript reading between Quick Chat modal and pop-out (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Apply N23 to both Quick Chat surfaces. Preserve the sender at send time, nest Markdown headings and keep streaming updates from moving a keyboard reader.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both views have a single transcript tab stop with Alt+Arrow navigation, named articles, per-turn headings and nested Markdown.
- [x] #2 Preserve original model or Docs provenance across model switches and pop-out. Respect focus during streaming and leave nested controls alone.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Reuses the Chat heading outline, model labels and keyboard conventions. Optional in-memory model metadata keeps older pop-out transfers readable. bunx vitest run --maxWorkers=1 useQuickChat. QuickChatHelper/ option-quick-chat-popout.test.tsx chat-model-label.test.ts Markdown.heading-outline.test.tsx passed 157 tests across 15 files after regression failures. Playwright Chrome mounted the shared transcript and real Markdown with 20 turns at 320/375/768/1024/1920px. Checked both navigation directions, model and Docs labels, h2 and h3 headings, nested link focus, scroll stability while streaming and no overflow. No manual screen-reader session. Shared UI lint 6987 files zero failures, strict and scoped TS, strict ratchet, copy lint with five tests and git diff --check passed. No touched Python.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Share one transcript for the Quick Chat dialog and both pop-outs. Give keyboard users one entry point, announce turn identity and position, preserve source information and keep focus stable during updates.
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
