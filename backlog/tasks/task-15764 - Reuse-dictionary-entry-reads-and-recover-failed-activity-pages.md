---
id: TASK-15764
title: Reuse dictionary entry reads and recover failed activity pages
status: Done
labels:
- webui
- dictionaries
- reliability
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolve the duplicate full-list request in the dictionary entry manager and the misleading empty history after its initial activity request fails. Audit TASK-15723.230 and TASK-15723.535 are recorded in PR #3732.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening and refreshing a 1,000-entry dictionary perform one unfiltered API read each. Group filtering, order and mutation recovery remain correct.
- [x] #2 Successful statistics remain visible when initial activity fails. Keyboard Retry reloads the same dictionary and offset once, and a confirmed empty history keeps its existing copy.
- [x] #3 A later-page error preserves the current rows. Retrying fetches the same page and a delayed reply cannot update another open dictionary.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduce both findings against current dev. Exercise the shipped row action, real TanStack Query cache, and keyboard recovery. Existing dictionary endpoints and cache conventions govern this fix. No new architectural decision is required.
Unchanged dev 99bb66c1ae fetched 1,000 entries twice. A real group named __all__ collided with the no-filter sentinel. Initial and page-two activity errors had no announced error, and the initial failure looked empty. Mounted regressions now cover one full request per open and refresh, one full and one filtered request per invalidation, selected row counts, concurrent delete rollback, acknowledged undo when refetch fails, keyboard recovery, genuine empty history, and late row responses.
Chromium exercised the actual Next /dictionaries page, FastAPI and SQLite with 1,000 entries and twelve API-recorded transformations. The drawer issued one GET carrying 1,000 records. Statistics stayed visible through a controlled 503 for activity. Keyboard Retry returned a real 200 at offset 0 and moved focus to Recent activity. The page-two 503 retained the first ten events, then keyboard Next reached the final two. Each failed offset was requested exactly twice, once for the failed attempt and once for recovery.
All 180 dictionary component tests passed, with nine focused checks repeated after final cleanup. The 145 backend cases plus all 11 PostgreSQL variants using the official per-test database fixture passed. Scoped TypeScript passed. ESLint reported 79 existing warnings, down from 83, without a new warning. Bandit scanned zero Python lines for this frontend change. The canonical record and four Backlog format tests passed. Existing endpoints, exact group comparison and paging contract are preserved.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3774. The original audit is PR #3732. The isolated runtime data and native browser receipt are separate from the repository changes.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
One canonical full-list query supplies the table, group options and order. Filtered views keep server group semantics. Mutations refresh each active view once, roll back only a rejected row, and keep a confirmed restore if a refresh fails. The statistics dialog distinguishes an unavailable activity page from empty history and offers keyboard recovery while keeping the selected dictionary and its valid statistics.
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
