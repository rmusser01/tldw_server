---
id: TASK-45.44.8
title: 'Migrate design-system product state: Prompt and Prompt Studio'
status: Done
assignee: []
created_date: 2026-05-14 03:19
labels:
- design-system
- webui
- extension
- product-state
dependencies: []
references:
- https://github.com/rmusser01/tldw_server/issues/1665
- Docs/superpowers/specs/2026-05-14-design-system-remaining-work-tracker-design.md
- apps/packages/ui/scripts/design-system-product-state-baseline.json
parent_task_id: TASK-45.44
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Mirror the linked GitHub product-area migration issue. Closure requires zero current product-state baseline exceptions for the owned path map area and the verification gates recorded in the GitHub issue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The linked GitHub issue owns current count and public status.
- [x] #2 Implementation PR tasks are created under this child when the area is too broad for one PR.
- [x] #3 Backlog notes record PR links and before/after count evidence.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
2026-12-12 closeout ([#1665](https://github.com/rmusser01/tldw_server/issues/1665)): [#4517](https://github.com/rmusser01/tldw_server/pull/4517) migrated the project picker and saved-run history alerts; [#4523](https://github.com/rmusser01/tldw_server/pull/4523) migrated availability labels in Evaluations and Optimizations. Merged verification: 16 blocked / 0 active / 0 stale to 0 / 0 / 0, with no baseline changes. The PRs passed 76 and 94 focused tests and their required CI.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The closeout verifier confirms zero blocked findings, zero active exceptions, and zero stale rows in this area. Closeout verification: `bun run verify:design-system-state` reports no issues, and the 54 guard tests pass. Bandit was skipped for this baseline and tracker-only closeout; no Python source changed.
<!-- SECTION:FINAL_SUMMARY:END -->
