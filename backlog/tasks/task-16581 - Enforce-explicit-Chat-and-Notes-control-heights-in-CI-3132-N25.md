---
id: TASK-16581
title: Enforce explicit Chat and Notes control heights in CI (#3132 N25)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The required type scale scan catches h-9 but overlooks equivalent h-[36px] and min-h-[2.25rem] controls. Align affected Chat actions and preserve large touch targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reject off-scale fixed Tailwind heights under 44px for native controls in shared and client sources, including variants, without flagging icons or status chips.
- [x] #2 Update affected controls and verify keyboard behavior, responsive sizing and required frontend checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing height rule and scoped required guard while keeping the repo-wide drift report advisory. The initial run failed both regression tests. The expanded guard detected three off-scale declarations in Chat. bunx vitest run --maxWorkers=2 chat-notes-color-classes.guard.test.ts drift-rules drift-report drift-cli PlaygroundStatusStrip Playground.cockpit Playground.horizon0c-layout-a11y Playground.responsive-parity playground-cockpit-actions Playground.transcript-log antd-theme.accessibility passed 512 tests across 18 files. Playwright Chrome node /private/tmp/work581/browser.cjs exercised the status strip and isolated Edit instructions and Exit focus mode JSX with both client styles at 320, 390, 640, 900 and 1280px. Tab and Enter invoked all five callbacks without overflow. Verified 44px touch and narrow targets and 28/32/40px desktop minimums. Shared UI lint, strict and scoped TypeScript, strict ratchet, copy lint and six tests, and diff checks passed. No Python files for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The required Chat and Notes check now recognizes explicit pixel and rem heights on native controls. Chat status actions, Edit instructions and Exit focus mode use the shared scale with larger touch targets.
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
