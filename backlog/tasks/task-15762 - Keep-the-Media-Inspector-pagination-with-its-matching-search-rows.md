---
id: TASK-15762
title: Keep the Media Inspector pagination with its matching search rows
status: Done
labels:
- webui
- media
- correctness
references:
- TASK-15723.109
- TASK-15723.101
- TASK-15046
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Media Inspector caches the rows for each search, while its media and notes totals live outside the query. Returning to cached results during a refresh can display another search’s totals. A failed uncached request can also display pages from a previous result. Reconcile the original WebUI audit cases TASK-15723.101 and TASK-15723.109 and correct the outstanding pagination behavior in the shipped inspector.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Returning to a cached query or page displays its own media and notes counts, total and pagination throughout its refresh. A completed refresh updates those counts and rows together.
- [x] #2 An uncached failed search has zero rows and pages. When one source fails in a mixed search the successful source contributes its own rows and total, and a retry can recover both.
- [x] #3 Pending or late requests from another page, filter or search cannot replace the active rows, counts or feedback. Preserve result order, page size and reset behavior, connection retirement and existing keyword discovery.
- [x] #4 Verify the existing render-loop repair on cold and uncached searches and the original reversed-response case through a mounted inspector search and its real query observer; record upstream ownership.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Current dev 99bb66c1aeccc52329ca2117c362d2a9dbd0aeb8. Reproduced through useMediaSearch and the real TanStack QueryClient on /media. Cached A returned A’s row with B’s 7/1 instead of 99/5; a failed current media search returned zero rows but 99/5. Two controls passed (cold 2 renders, uncached 4 additional; reversed/canceled A success and error after B). TASK-15046 commit 4d7b378870 already stabilizes empty results for audit .101. Authority cancellation from 645e58c6a7 already handles the original late-transport .109 case. Audited all 120 open PR file lists, including #3269 and #3071; neither supplies query-owned counts. ADR review: local observer result ownership only, with the current server contract and connection authority; no new ADR required. Plan: red mounted tests, implement query-owned counts, verify the shipped inspector and broader Review suite.
TDD on 99bb66c1ae: three of five mounted cases failed for the cached 401-result query, failed second page, and mixed-source counts exposed before completion. The two filter/page reversal controls already passed. The five cases pass with all values tied to one completed query. The hook preserves the public refetch row-array contract consumed by delete navigation and restore/undo. Real metadata search, native Notes pagination, connection retirement and keyword fallback run in the existing tests. All 825 assertions across 99 Review and Media files passed using the shared UI Vitest executable and the WebUI Vitest setup. The standard WebUI executable passed 823; its two unrelated snapshot-state failures in ContentViewer.stage1 reproduce on untouched dev and pass with the package-owned runner (historical TASK-15723.238).
Chromium, shipped Next.js /media, 3/3 passing: the initial inventory showed 20 of 401 and page 21. A narrow search showed seven of seven with one page. During a delayed return the cached inventory still showed 401, then the completed refresh showed 99/five pages. Next paged once to 21–40 of 99. A 503 search showed zero of zero and removed the Next control; Enter retried and loaded 20 of 24 with two pages. Separate empty and unsupported server profiles displayed first-ingest guidance and Retry connection respectively. Scoped TypeScript and git diff checks passed. ESLint had zero errors and the same 45 warnings as dev. Bandit scanned the touched TypeScript directory and found zero Python lines.
Submitted against dev in https://github.com/rmusser01/tldw_server/pull/3772. Audit PR #3732 contains the original evidence; PR #3758 records the independently repaired render loop. The four Backlog format tests, canonical task check and unique-ID check passed.
Follow-up to the runner qualification. The two ContentViewer snapshot failures occurred with a reused installation that resolved WebUI Vitest against jsdom 27.4 and shared Vitest against jsdom 28.1. A clean install of the committed 99bb66c1 lockfile resolved both to the same Vitest 4.0.18 peer set with jsdom 28.1. Using unchanged source and CI mode, all 33 mixed WebUI and shared checks and 27 shared-package checks passed, including both snapshots. TASK-15768 in #3758 records the blob-verified upstream fix.
The combined regression run with TASK-15873 exposed a transport-fixture assumption. All five result-ownership cases waited on the exact unadorned list URL; the real client can request type metadata on that same page. Preserve the exact page, size and other filters while recognizing the optional list metadata field.
The five ownership cases pass both on this release branch and with the optional type metadata field from PR #3843. The joint run passed all 32 pagination, type discovery, result display and onboarding cases across four suites. The controlled transport matches the page and its result filters while allowing the optional list metadata parameter. Scoped ESLint and whitespace checks passed.
When selected for the dev merge queue, integrated dev ecdce6f87ca1 and verified the generated OpenAPI fingerprint 1f9321ee469b and its committed path list. An explicit refresh clears the account's cached media types and returns the refreshed row list to navigation and undo. Search totals stay with their matching rows. All 137 tests across ten Media Inspector and navigation suites passed on the integrated commit.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Media Inspector now caches each result page and its media and notes totals as one query response. Page controls follow the visible rows during cached refresh, failure, retries and partial mixed-source results. Navigation and undo still receive the refreshed row list. TASK-15046 already resolved the cold-render issue and the prior authority change already discards late responses. Five focused regressions, 825 broader assertions and three native Chromium workflows passed.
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
