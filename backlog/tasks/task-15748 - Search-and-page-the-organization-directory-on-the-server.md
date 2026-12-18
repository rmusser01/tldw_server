---
id: TASK-15748
title: Search and page the organization directory on the server
status: Done
labels:
- webui
- admin
- organizations
- pagination
references:
- https://github.com/rmusser01/tldw_server/pull/3740
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The organization directory on dev sends search even though FastAPI expects q, and it only requests the first 100 rows. Wire the mounted table to server pagination and preserve the active query and page when access returns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Typing a query and pressing Enter sends q, starts at offset zero and ignores a late response from the previous search.
- [x] #2 With 101 organizations, the user can fetch the page containing organization 101 without fetching intermediate pages or every row.
- [x] #3 Refresh, errors and keyboard recovery retain the requested dataset and its row expansion. Preserve supported response shapes.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Follow-up to TASK-15723.333 on PR #3732. The related in-place member access recovery in #3740 also reloads the directory. This batch shares that request owner. ADR assessment: the established offset pagination and authority-scoped requests remain in use.
The current dev organization endpoint accepts q, limit and offset. The WebUI sent search and requested the first 100 rows once. Three mounted regressions failed before the repair, covering the search wire contract, the latest submitted query on refresh, and an unreachable later-page retry. The existing nested pagination control passed in the same run.
The table now loads 20 rows for the requested page. A submitted filter resets the cursor, superseded responses cannot replace the active view, and refresh or keyboard retry retains the submitted query and page. The admin client also translates its existing search option into q. Reduced server totals, older complete arrays and exactly-full legacy pages have regression coverage.
Verified with an isolated real FastAPI server from dev 0cb8fe10f705ab2b14e46925783c4fdc49b53a51, SQLite, the configured single-user key and native Chromium. Seeded 101 organizations through the admin API. Four successful browser GETs covered the initial load, the first search at offset 0, page 6 at offset 100, and a narrower search at offset 0. Every request had limit 20. The browser displayed the expected final record and the single matching row. No directory responses were intercepted.
All nine mounted pagination tests passed, including an expanded organization restored to the same query and sixth page by keyboard after a directory denial. The associated roster, component and transport checks passed. Scoped TypeScript, ESLint and diff checks passed. Bandit has no Python source in the change.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The organization directory can search all server records and open later pages directly. PR #3740 carries this fix with its member-list access recovery and the regression suite.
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
