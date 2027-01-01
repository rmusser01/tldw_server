---
id: TASK-45.44.12.12
title: Use the shared LoadingState announcement in Connection Web
status: Done
labels:
- design-system
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the remaining Writing and Review product-state finding tracked by https://github.com/rmusser01/tldw_server/issues/1669. Move the existing graph loading announcement to the shared primitive without changing graph, recovery, or localization behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Return the canonical LoadingState with the existing loading label and layout in Connection Web.
- [x] #2 Preserve a single status announcement and keep existing LoadingState consumers unchanged by default.
- [x] #3 Verify graph recovery, shared loading-state coverage, and removal of the only Writing and Review guard finding without baseline edits.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Connection Web now returns the canonical LoadingState for the full-height graph placeholder and inline refresh indicator. The existing translated label, one status region, and graph/retry behavior are preserved.

LoadingState accepts an explicit status role without changing its default. In overlay mode only the indicator, not the underlying content, is part of that region. The shared component examples document the option.

The six new or tightened assertions failed against the old implementation. All 83 focused graph, LoadingState, and guard tests passed with the change. Changed-file ESLint and git diff --check passed.

The product-state verifier still exits 1 for existing findings elsewhere. Only GraphLoading was removed (62 to 61 blocked); 21 active exceptions and 16 stale rows are unchanged.

Bandit was skipped because no Python files changed.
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
