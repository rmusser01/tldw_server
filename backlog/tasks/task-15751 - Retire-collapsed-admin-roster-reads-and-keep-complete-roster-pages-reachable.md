---
id: TASK-15751
title: Retire collapsed admin roster reads and keep complete roster pages reachable
status: Done
labels:
- webui
- admin
references:
- TASK-15723.502
- TASK-15723.503
- TASK-15748
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Finish the nested member-panel lifecycle and legacy pagination boundaries in TASK-15723.502 and TASK-15723.503. Preserve the outer organization directory and its checked authorization behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After closing either member panel, delayed responses cannot update the visible page. Reopening revalidates the selected roster and retains its current page and keyboard access.
- [x] #2 For organization members and teams, a full final plain-array page remains reachable when a user probes beyond its last row. Empty lists and the 101st row continue to work with bounded explicit paging.
- [x] #3 Open-panel out-of-order success, failure and loading ownership, current denial recovery, scope and focus retain their existing behavior.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
On unchanged dev 0cb8fe10f7 the active request guards from eb0c8c9e52 passed on both rosters. The nested paging from 54d6cd40ab reached entry 101 with limit 20 and offsets 0 through 100 and returned to page one without prefetch. The mounted probes found six failures on dev and on pushed PR #3740 at 4e6488a65d: both panels retained a late ordinary error on reopening, closed 403s affected the directory, and both exactly-20 legacy collections hid all pagination after an empty next page. All nine permanent regression cases failed on the outer-directory parent 93bec56f8d. The nested fix passed 459 shared Admin/client tests across 60 files, with all 57 directly related tests repeated on the final source, plus all 18 independent mounted controls. Scoped TypeScript and git diff checks passed. ESLint reported the same nine pre-existing explicit-any warnings and zero errors on the parent and fix. Bandit cannot parse these TypeScript files. The mounted controls use the real admin domain methods with synthetic transport responses; no live role changes were performed.
Published with the directory and member-list recovery in https://github.com/rmusser01/tldw_server/pull/3740 against dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Collapsing an organization or team unmounts its nested content and retires pending reads. The verified connection retains pagination coordinates so reopening fetches fresh roles and rows on the selected page. A stale closed-panel response cannot replace the current status or recheck the directory. If a user selects the page beyond a complete legacy organization-member or teams list, the table returns to its last populated page. Keyboard focus returns to that table’s Refresh control when its focused paging control is retired.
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
