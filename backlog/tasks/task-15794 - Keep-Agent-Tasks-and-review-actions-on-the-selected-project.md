---
id: TASK-15794
title: Keep Agent Tasks and review actions on the selected project
status: Done
labels:
- webui
- agents
- reliability
references:
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3800
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On /agent-tasks an earlier project list or review completion can replace the rows and actions under the current selection. Follow-up to TASK-15723.315 in PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Late success, failure, or mutation from a previous selection cannot change the visible list, loading, diagnostics, or error, including when returning to the same project.
- [x] #2 A review from the selected project sends its own task ID and refreshes only the current list. Existing unsupported and filtered workspace states still work.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Stages: reproduce with deferred mounted requests, tie list state and action completions to the selected scope, then verify focused routes and publish. Current dev and open PR #3269 both accept obsolete list results. ADR-016 governs existing persistence. No new ADR is required for component request ownership.
Seven project-switch regressions failed on dev before the repair. An additional pending-connection test failed until the list retired while canonical configuration was resolving. All eight passed after the repair, along with the 14 existing Agent Tasks cases in both package runners. The shared ACP, Research and connection tests passed 149/149. The changed component and tests passed TypeScript with their runtime router and canonical ESLint. Two native Chromium journeys exercised the shipping Next route with controlled HTTP. In both, Beta remained selected, keyboard Approve sent task 80, and Alpha had exactly one list read. One held an Alpha list response and the other returned a late 404 for an Alpha review. No page errors. Backlog normalization and diff checks cover records. No Python code changed for Bandit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Switching projects, workspace filters, or connections retires the previous task list and diagnostics. Create, run and review completions only update the selection that issued them. An authorized action on a previous project may finish on the server without changing the current screen.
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
