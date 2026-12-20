---
id: TASK-16623
title: Nest ARIA headings in compatibility-mode Chat replies (#3132 N23)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Native heading normalization skips markup such as a div with role=heading, allowing reply titles to compete with workspace or speaker headings. Keep both forms in one outline in compatibility mode.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Normalize native and ARIA headings together, including skipped ranks, workspace offsets, missing levels, and clamping.
- [x] #2 Preserve inline content, standalone markup and unrelated roles, and verify keyboard reading levels in Chromium.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing rich text heading normalization and keeps both Markdown modes on the same rank calculation. Two regression tests failed before implementation. bunx vitest run --maxWorkers=2 Markdown.heading Markdown.surfaces Message.heading-offset Message.error-recovery chat-rich-text Playground.transcript-log.integration chat-notes-color-classes.guard.test.ts passed 229 tests across 10 files. WebUI ./node_modules/.bin/playwright test e2e/smoke/chat-message-views.spec.ts --project=chromium --grep 'keyboard readers|compatibility headings' --workers=1 --retries=0 passed 2 tests including all three message views and 120 virtualized turns. Shared lint, strict and scoped TypeScript, strict ratchet, copy guard with 10 tests and diff checks passed. No Python changes for Bandit. Browser heading and focus assertions do not verify audible screen reader speech.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolve ARIA and native heading ranks in document order during compatibility rendering. Apply workspace offsets in the same pass, retain inline content and avoid changing standalone pages without an offset.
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
