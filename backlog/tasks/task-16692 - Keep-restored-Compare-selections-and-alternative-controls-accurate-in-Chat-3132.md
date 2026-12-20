---
id: TASK-16692
title: Keep restored Compare selections and alternative controls accurate in Chat
  (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A saved choice can outlive a failed answer. Keep the Compare summary, alternatives disclosure and selected-answer actions consistent with available replies without rewriting stored preferences.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Failed or missing answers are excluded from restored selection feedback, collapse and bulk split.
- [x] #2 Name selected models separately from a chosen answer and expose alternative visibility through aria-expanded.
- [x] #3 Test mixed and failed saved choices, recovered responses and keyboard disclosure with frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. These derived presentation and action filters leave persisted Compare choices unchanged. Two red tests reproduced hidden alternatives and an invalid bulk action. From apps/packages/ui, bunx vitest run --maxWorkers=2 PlaygroundCompareCluster PlaygroundChat.winner-copy PlaygroundChat.diff-preview compare-normalized-preview compare-response-diff useCompareMode Message.error-recovery.integration chat-notes-color-classes.guard passed 206 tests in 9 files after preloading the Markdown module in suite setup to prevent a lazy import timeout. Playwright Chromium with isolated Compare controls, mocked message bodies and services, and both WebUI and extension styles at 320 and 1280 pixels verified failure, recovery, selection label, Enter and Space disclosure and retained focus. Full and changed copy checks passed. Shared UI lint passed 7026 files, strict project and scoped TypeScript passed and strict ratchet passed 32 files. No native screen reader session. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ignore saved selections without an available answer when presenting Compare choices and bulk actions. Distinguish selected models from a chosen answer and expose alternative visibility to assistive technology.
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
