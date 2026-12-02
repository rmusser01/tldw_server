---
id: TASK-15759
title: Page reading highlights on the server and recover a shortened last page
status: Done
labels:
- webui
- collections
- performance
references:
- TASK-15723.210
- TASK-15723.521
- https://github.com/rmusser01/tldw_server/pull/3732
- https://github.com/rmusser01/tldw_server/pull/3768
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The Highlights tab lists the entire reading library and starts one highlight request for every article before it renders page one. Deleting the sole row on page two also leaves a populated library showing an empty state. Use one owner-scoped highlight page from the API, retain the article title and filters, and preserve older-server browsing with bounded and retryable reads.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The first modern page issues one highlight request at 40 and 401 articles. Grouping, literal text and color filtering, stable pagination and existing per-item reads remain usable.
- [x] #2 Deleting the only last-page row, refreshing a shortened collection and receiving an empty collection leave the store and the visible page at a valid position.
- [x] #3 When the aggregate endpoint is absent, per-article reads have a fixed concurrency bound, successful articles stay available after a failed read, and Retry targets the failed work. A refused aggregate read stays a refusal.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Product follow-up to TASK-15723.210 and .521 from #3732 on dev 99bb66c1ae. ADR assessment: reuse the existing per-user Collections DB access and paging conventions. ADR-069 governs the generated client path and fingerprint.
Ten mounted workflow cases failed on dev before the fix. A browser integration check additionally caught the new path missing from the scoped transport registry. A permanent regression exercises just the four concrete methods used by the aggregate page, legacy reads and deletion. A separate failing typing test now verifies the 300 ms shared debounce.
The canonical Python 3.12 OpenAPI exporter matched the dev baseline before generation. The change adds one path and two schemas, with all prior paths and schemas identical. PostgreSQL 18 and SQLite tests cover authority, literal Unicode/percent/underscore text, default colors, stable order and out-of-range totals. Bandit reported zero findings on the touched production scope. ESLint reported no errors and existing explicit-any warnings in the collections domain.
The backend, generated API contract, browser client and regressions are in https://github.com/rmusser01/tldw_server/pull/3768.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced 6b5c0c712aad and confirmed the committed path union. The focused checks passed 9 backend cases and 16 mounted UI cases. The backend count includes 1 cases in the PostgreSQL 18 fixture run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The Highlights tab requests only the visible page and its total. Libraries of 40 and 401 articles each produced one aggregate HTTP request. A five-row database page used two reads at both sizes. Older servers retain per-article support on 404/405 with at most eight outstanding reads. One failed article among 401 leaves the other 400 available; keyboard Retry fetches only the missing article. Other aggregate failures keep the normal page retry. Search and color apply to the whole collection, grouping retains article identity, and deleting or refreshing a shortened last page restores a valid position in the store.

All 387 focused UI, client and transport tests, 59 Reading and privilege tests and both PostgreSQL integration cases passed. Real Chromium against Next and SQLite FastAPI loaded page one of a 401-article library with exactly one highlight GET, deleted the lone page-two highlight by keyboard, returned to 20 rows, searched a literal accented note and opened its article. The saved-page and per-item APIs still worked in a real FastAPI application. CI-matching OpenAPI fingerprint and path checks, scoped TypeScript and the Backlog format tests passed.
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
