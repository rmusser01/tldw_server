---
id: TASK-16603
title: Make nested composer Tools Escape coverage deterministic (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A broad composer run caught an assertion racing the shared dialog focus handoff. Wait for the documented initial focus and then exercise the intended Escape origin.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Assert actual dialog entry before moving to each test origin.
- [x] #2 Check both Escape steps and focus restoration in the full composer suite.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Only the test changes. The original run failed at the trigger assertion with focus already inside the dialog. usePopoverDialog moves focus there on the next frame. Assert this handoff before deliberately focusing the required origin. bunx vitest run ComposerToolbar.customize.test.tsx -t 'closes the actual' passed both cases on three consecutive runs. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-cli.test.ts drift-report.test.ts drift-tokens.test.ts src/components/Chat/composer/__tests__ ComposerToolbar PlaygroundToolsPopover usePopoverDialog passed 862 tests in 43 files, including all 33 Customize tests. Shared UI lint, strict TS, strict ratchet, scoped TS and diff checks passed. No runtime or Python changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Exercise Escape from both popup origins after initial dialog focus and retain the two-step dismissal and return focus assertions.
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
