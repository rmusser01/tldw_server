---
id: TASK-16601
title: Enforce Chat and Notes scale checks on imported UI controls (#3132)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The native control guard misses explicit Tailwind heights and radii on Ant Design and shared icon buttons. Use source-aware JSX checks to cover direct controls while preserving unrelated components and artwork.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Detect compact height and radius violations for supported imported controls including aliases while ignoring shadowed and unrelated components.
- [x] #2 Resolve surfaced violations and verify both client scans and design drift tooling.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing drift scanner and required Chat and Notes guard without changing the CI gate or control scale. The red fixture returned zero of six expected violations, then scanning found five real overrides. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-cli.test.ts drift-report.test.ts drift-tokens.test.ts MessageActionsBar PlaygroundUserMessage Sidebar.server-only-history Message.heading-offset NotesUxRemediation.adr142 Playground.transcript-log.integration passed 319 tests in 15 files. Copy lint and 7 tests, strict TS, strict ratchet, scoped UI TS, shared UI lint and git diff checks passed. node scripts/verify-design-system-drift.mjs --output /private/tmp/work601/report.json completed with advisory findings and no stale exceptions. Chrome node /private/tmp/work601/browser.cjs passed 10 cases with both client styles from 320 through 1920 px, real message action and toolbar buttons and a drawer with simulated queries. Checked computed corners, heights, Enter and Escape focus. No Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Recognize directly imported Ant Design controls and shared icon buttons in the scale guard. Apply the 8px shared radius to message actions and the chat search field. Computed styles and unknown wrappers still need review.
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
