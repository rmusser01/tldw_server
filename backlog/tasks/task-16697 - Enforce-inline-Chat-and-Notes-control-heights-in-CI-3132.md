---
id: TASK-16697
title: Enforce inline Chat and Notes control heights in CI (#3132)
status: Done
labels:
- frontend
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The shared scale checks Tailwind controls but misses fixed heights passed via React styles. Cover the same controls and measurement units without changing relative sizing or touch targets.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report off-scale numeric, px and rem React height and minHeight values for known controls while preserving layout findings.
- [x] #2 Respect overrides, variants, non-control content and larger touch targets in the blocking Chat and Notes checks.
- [x] #3 Run the shared drift tests, both client guards and frontend gates.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This extends the existing shared control scale without changing its values or component APIs. Red tests confirmed missing numeric, px, rem and shorthand checks. From apps/packages/ui, vitest run --maxWorkers=1 chat-notes-color-classes.guard.test.ts drift-rules.test.ts drift-report.test.ts drift-tokens.test.ts drift-cli.test.ts passed 214/214. The initial WebUI harness used a wrong working directory for two token fixtures and timed out on a CLI case. The package suite passed all three. Exact CI command bunx vitest run chat-notes-color-classes.guard.test.ts passed 22/22. Shared hooks lint, strict tsc, strict ratchet, node --check and git diff --check passed. Lint only, no rendered surface changes. Dynamic values and relative sizes remain outside fixed-length enforcement. No Python changes for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Apply the existing Chat and Notes control height scale to resolved React styles, preserving the separate layout report, style overrides and larger touch targets.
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
