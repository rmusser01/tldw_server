---
id: TASK-15873
title: Discover library media types beyond the visible result page
status: Done
labels:
- webui
- media
- performance
references:
- https://github.com/rmusser01/tldw_server/pull/3843
- https://github.com/rmusser01/tldw_server/pull/3732
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete WebUI audit finding TASK-15723.125 after the initial library mount cost was repaired. Let the media type filter discover values outside the current result page while preserving the single initial listing and account-local data boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Opening the type filter discovers the signed-in library’s available media types without scanning result pages, preserves typed filtering, and reuses fresh results.
- [x] #2 Retain visible-page types when the backend is older or temporarily unavailable and invalidate discovery on account changes and explicit refresh or ingestion.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit source: TASK-15723.125 in PR #3732. PR #3758 fixed the initial one-request behavior; #3772 adjusts search result ownership and #2738 covers playlist ingestion.
Plan: verify the missing type on page one, then include a bounded set of active type names in the existing first-page listing and use it alongside observed row types. Preserve existing account lifecycle cancellation, visible-page fallback and typed search. ADR required: no new decision. Docs/ADR/020-db-management-per-user-paths-and-content-backend.md governs the per-user DB dependency. The facet uses the same SQLite file or PostgreSQL request/RLS context, and active-row predicates, as listing. Docs/ADR/069-frontend-api-contract-package.md governs the generated API contract.
Before the change the API returned no media_types facet, the hook showed only the current page type, and an incompatible optional metadata reader returned HTTP 500. Regression coverage includes the signed-in SQLite request dependency for two individual library owners, soft-delete/trash filtering, a SQL bound, the old response shape, account retirement, 24-hour expiration, explicit refresh, and a temporary listing failure across a same-account session revisit. Only a successful current-owner response can populate the in-memory facet. WebUI CI scope passed 375 tests across 19 files and shared UI passed 359 across 17. The Python scope passed 298 tests with one unrelated deep-JSON metadata case separately reproduced on the unmodified dev base. Source and published user guides are synchronized. The API contract fingerprint was regenerated and checked; scoped Bandit reports no findings.
A real Chromium revisit exposed an additional first-ingest screen hiding verified cached types when the media listing temporarily failed. Added full-page coverage, kept the Inspector controls available with a confirmed owner facet, and clear stale type options when a successful response identifies a genuinely empty library. A live PostgreSQL 18 run of the official restricted-role migrated_runtime fixture passed for two ordinary owners with different types (one test, zero skips). The signed-in browser also confirmed a single initial 20-row listing, audio stored on page two, an HTTP 200 typed audio search, a fresh revisit without another facet, and explicit refresh revealing newly added HTML.
Native authenticated browser on the previous dev backend: the first 20 PDFs offered PDF only; page two exposed Audio and typed search returned the correct recording (200). With the enhanced server, a temporarily failed list request still offered Audio and newly added HTML. After physically shutting down the backend, returning within the current application continued to offer cached Audio. Fully reloading the page while the backend stayed stopped displayed the existing connection-recovery screen and no picker. The application does not persist this account-bound cache across reloads. Full-page and ResultsList regressions also keep first-ingest instructions for genuinely empty libraries.
Final affected frontend suites after first-ingest rendering correction: 423/423 WebUI tests across 23 files, 407/407 shared UI tests across 21 files, scoped ESLint and WebUI TypeScript passed. The three directly affected behavior suites passed 27/27. The unrelated metadata JSON test is reproduced on dev; the 298 other backend cases and the separate PostgreSQL 18 test passed.
A final authenticated Chromium pass confirmed both cached types remained visible during a failed listing and the existing-library result pane omitted the first-ingest tutorial.
Resolved the merge conflict against dev at 37c94bba522a by regenerating the OpenAPI fingerprint from the combined backend. The independent export reproduced b63d20a955a7 and confirmed the committed path union. The focused checks passed 5 backend cases and 27 mounted UI cases. The backend count includes 1 cases in the PostgreSQL 18 fixture run.
When selected for the dev merge queue, integrated dev 2d9ee082597f and verified the generated OpenAPI fingerprint 380666e0e991 and its committed path list.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The initial listing can provide up to 500 distinct active, visible media types without loading further pages. Typed search reaches matching items beyond the first page. Verified same-account visits reuse the in-memory result for up to 24 hours, explicit refresh and completed ingestion invalidate it, and older servers continue to discover types through ordinary pagination. Authenticated Chromium, SQLite multi-library integration and PostgreSQL 18 ordinary-role coverage exercised the behavior. PR #3843 targets dev.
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
