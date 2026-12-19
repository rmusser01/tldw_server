---
id: TASK-16833
title: Detect literal CSS and inline font sizes in advisory type scale lint
status: Done
labels:
- frontend
- design-system
- ci
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Extend TASK-16380 for #3132 N25. The existing drift scan flags pixel text utilities but misses equivalent CSS declarations, arbitrary properties and inline React styles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Report raw pixel font sizes with accurate locations across declarations, JSX styles, and arbitrary properties while preserving named sizes, theme definitions, and non-styling values.
- [x] #2 Verify the existing advisory CLI and its JSON output without changing enforcement policy.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Extends the existing advisory rule under ADR-098 without changing enforcement. bunx vitest run --maxWorkers=2 src/design-system/__tests__/drift- passed 187 tests after three red cases. bun run report:design-system-drift --output /private/tmp/drift506/report.json analyzed 4146 files across four roots with zero report errors and found 37 literal pixel declarations or inline sizes. Shared hooks, strict TS, ratchet, scoped tsc, copy lint and five tests, Node syntax, ESLint and diff checks passed. No Python in touched paths. CLI-only change verified through the report artifact.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Detect pixel font sizes in declarations, React styles and arbitrary properties while preserving source locations, overrides and token exclusions.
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
