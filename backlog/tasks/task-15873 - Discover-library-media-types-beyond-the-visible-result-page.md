---
id: TASK-15873
title: Discover library media types beyond the visible result page
status: In Progress
labels:
- webui
- media
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Complete WebUI audit finding TASK-15723.125 after the initial library mount cost was repaired. Let the media type filter discover values outside the current result page while preserving the single initial listing and account-local data boundaries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Opening the type filter discovers the signed-in library’s available media types without scanning result pages, preserves typed filtering, and reuses fresh results.
- [ ] #2 Retain visible-page types when the backend is older or temporarily unavailable and invalidate discovery on account changes and explicit refresh or ingestion.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Audit source: TASK-15723.125 in PR #3732. PR #3758 fixed the initial one-request behavior; #3772 adjusts search result ownership and #2738 covers playlist ingestion.
Plan: verify the missing type on page one, then include a bounded set of active type names in the existing first-page listing and use it alongside observed row types. Preserve existing account lifecycle cancellation, visible-page fallback and typed search. ADR required: no new decision. Docs/ADR/020-db-management-per-user-paths-and-content-backend.md governs the per-user DB dependency. The facet uses the same SQLite file or PostgreSQL request/RLS context, and active-row predicates, as listing. Docs/ADR/069-frontend-api-contract-package.md governs the generated API contract.
Before the change the API returned no media_types facet, the hook showed only the current page type, and an incompatible optional metadata reader returned HTTP 500. Regression coverage includes the signed-in SQLite request dependency for two individual library owners, soft-delete/trash filtering, a SQL bound, the old response shape, account retirement, 24-hour expiration, explicit refresh, and a temporary listing failure across a same-account session revisit. Only a successful current-owner response can populate the in-memory facet. WebUI CI scope passed 375 tests across 19 files and shared UI passed 359 across 17. The Python scope passed 298 tests with one unrelated deep-JSON metadata case separately reproduced on the unmodified dev base. Source and published user guides are synchronized. The API contract fingerprint was regenerated and checked; scoped Bandit reports no findings.
A real Chromium revisit exposed an additional first-ingest screen hiding verified cached types when the media listing temporarily failed. Added full-page coverage, kept the Inspector controls available with a confirmed owner facet, and clear stale type options when a successful response identifies a genuinely empty library. A live PostgreSQL 18 run of the official restricted-role migrated_runtime fixture passed for two ordinary owners with different types (one test, zero skips). The signed-in browser also confirmed a single initial 20-row listing, audio stored on page two, an HTTP 200 typed audio search, a fresh revisit without another facet, and explicit refresh revealing newly added HTML.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
