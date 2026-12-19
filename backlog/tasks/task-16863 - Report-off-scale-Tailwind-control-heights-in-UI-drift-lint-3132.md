---
id: TASK-16863
title: Report off-scale Tailwind control heights in UI drift lint (#3132)
status: Done
labels:
- frontend
- accessibility
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Named height utilities escape the arbitrary layout scan. Use control context to review default-size inconsistencies without flagging icons or layout containers.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report off-scale named heights for native action controls in JSX and HTML, including composed classes and responsive variants.
- [x] #2 Keep the repository scan advisory and verify the rule against actual Chat and Notes sources and negative fixtures.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the advisory inventory described in ADR-098 without changing enforcement. bunx vitest run --maxWorkers=2 drift- chat-notes-color-classes.guard.test.ts antd-theme.accessibility passed 346 tests. bun run report:design-system-drift --output /private/tmp/scale537/drift.json completed with 4153 files analyzed and 137 control height review candidates including 20 across the primary Chat and Notes directories. HTML fixtures exercise the analyzer directly, static HTML remains outside CLI discovery. Shared hooks, strict and scoped TypeScript, strict ratchet, copy lint and 5 tests, diff checks passed. No runtime UI or Python changes. Scope documented in report limitations.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Report named Tailwind heights on native buttons, selects and single-line inputs while preserving 44px touch targets and skipping nested icon selectors.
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
