---
id: TASK-15802
title: Recover Sources detail requests and page tracked paths
status: Done
labels:
- webui
- sources
- accessibility
references:
- TASK-15723.220
- TASK-15723.221
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3812
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On /sources/:sourceId, network or access failures are currently shown as a missing source or an empty filter. The same detail page renders every matching path in one operation. Give each query its own recovery state and cap mounted rows while preserving the API and row actions. Tracks the current behavior from audit findings TASK-15723.220 and TASK-15723.221.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show loading, successful data/empty, 401/403, 404 and transient failures for the detail and tracked-item reads. Keep confirmed cached data visible on a transient refresh and hide it on denied or missing responses. Keyboard retry recovers the failed read.
- [x] #2 For 500 and 5,000 matching paths render at most one bounded page at a time. Apply filters before paging, show correct totals, reach late rows, and retain the correct actionable row or return keyboard focus to the list when reattachment removes it.
- [x] #3 Exercise both detail and items on the real query hooks, supported Sources navigation and the passing index capability/error coverage.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Baseline origin/dev 99bb66c1ae. The canonical backend GET returns a full list, so this change will page the existing client result and preserve the public API. ADR assessment: existing local UI state and form interactions are retained. No public contract or durable rule changes and no new ADR is required. The obsolete index expectation in TASK-15723.522 was separately removed by 8ac5f346d8925175bde1bdb046a2de4a27839be5 (TASK-13817).
Source detail and tracked items now distinguish pending, successful empty, authentication required, denied, missing and temporary failure. Each read has an independent retry. A transient refresh retains the last success; an authoritative 401, 403 or 404 clears it so a later transient failure cannot redisplay revoked data. Tracked rows are fetched only after the parent detail is readable.
Filtered results are paged locally in groups of 50 with the shared keyboard-accessible Pagination component. The current API returns an entire array. Source switches reset filters, page shrinkage clamps to the last available page, and a removed reattach action returns keyboard focus to the tracked-items region when the user is still there.
Red on origin/dev 99bb66c1ae: source 503 presented as missing, tracked-item 403 appeared empty, initial pending reads lacked a status, and 500 paths mounted at once. Four additional cases reproduced the stale-cache sequence success, denial, temporary failure. All 87 shared Vitest tests and two WebUI tests passed. Three FastAPI/SQLite tests passed for listing paths, reattaching a detached row, and the subsequent sync. Chromium 145 exercised status 403, item retry after 503, 5,000 paths with 50 rows on the first and last pages, filtering, the actual reattach POST for row 5,000, focus after removal, true empty, revoked cache followed by 503, and navigation back from 404. Scoped TypeScript, ESLint, locale mirror and diff checks passed. Bandit found no Python in the touched frontend scope. Existing API and documentation contracts remain applicable.
Pull request #3812 targets dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Separated failures from empty Sources results, preserved usable cached data until an authoritative rejection, and limited the tracked-item DOM to a 50-row page. Filters are applied before paging, with a stable row ID and keyboard focus after reattachment.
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
