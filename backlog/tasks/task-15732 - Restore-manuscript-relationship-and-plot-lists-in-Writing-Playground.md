---
id: TASK-15732
title: Restore manuscript relationship and plot lists in Writing Playground
status: Done
labels:
- webui
- writing-playground
- api-contract
references:
- TASK-15723.405
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix the three remaining list contracts from TASK-15723.405 in audit PR #3732. Character and world-info readers already accept canonical lists on dev. Relationship, plot-line and plot-hole readers still return raw arrays to components expecting named fields, so populated projects appear empty.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the five manuscript readers returns its populated or empty canonical collection under the existing caller key, preserving wrapped legacy totals and correct scene-link and citation array contracts.
- [x] #2 Existing Writing Playground consumers render relationship and plot rows from the canonical FastAPI shape with no change to the transport URL or public API.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This restores the existing response contract at the frontend service boundary. Stages are reproducing the three remaining regressions, adapting those responses, and verifying current callers and compatibility. Audit finding TASK-15723.405 is tracked in https://github.com/rmusser01/tldw_server/pull/3732.
On dev, three contract cases returned raw arrays and a rendered Plot tab could not display the saved plot title. Character and world-info tests already passed. All four failed cases passed after adapting relationships, plot lines, and plot holes. The service tests cover all five canonical lists, empty arrays, and older wrapped totals. The rendered views show both plot rows and the named relationship between graph nodes. Existing AI agent tests use real character/world-info readers.
Verified 511/511 tests under the shared UI package Vitest configuration. All 33 focused cases also passed using the separate frontend extension configuration. A broad run with the latter runner produced inconsistent DOM Event errors in unrelated suites; the package-native run passed all 511 with zero skips. Five FastAPI integration cases passed, including actual character, relationship, world-info, plot and scene-link operations. Scoped TypeScript, ESLint and git patch checks passed. No Python source changed.
Published for review in https://github.com/rmusser01/tldw_server/pull/3743.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Writing Playground renders the stored relationships, plot lines and plot holes from the three canonical array endpoints. Named response envelopes, their totals, character/world reads, scene/citation arrays, and existing access behavior remain compatible.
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
