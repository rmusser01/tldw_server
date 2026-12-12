---
id: TASK-16365
title: Validate feed contents before saving Watchlist RSS sources
status: Done
references:
- Docs/Design/Watchlists_Feed_Validation.md
- Docs/API-related/Watchlists_API.md
- Docs/ADR/026-security-outbound-egress-and-ssrf-policy.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Port the completed Watchlists feed validation to current dev and verify RSS, Atom, and homepage URLs against a real OPML import. The original local task was TASK-12030, which is already assigned on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Save reachable RSS and Atom feeds and reject a regular homepage through Watchlists import.
- [x] #2 Preserve per-entry results and reference the live verification in a PR against dev.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-026 already governs the tenant checks. Current dev sanitizes HTTP status failures, so the probe uses its response-header callback and bounded stream. Dev source preview retains alternate-feed discovery.
Live OPML import against an isolated SQLite watchlist saved https://xkcd.com/rss.xml and https://blog.rust-lang.org/feed.xml. It rejected https://rust-lang.org/ with Website guidance and no source record. A separate GET confirmed exactly two persisted sources in the watchlist.
Verification on the dev-based candidate: 62 backend tests passed. Frontend verification passed 63 focused, 122 accessibility, and 57 scale tests. Scoped Bandit reported no new findings. Ruff lint and formatting passed for the new Python files.
Draft PR against dev: https://github.com/rmusser01/tldw_server/pull/4171
PR CI follow-up. Required Checks run 47047393601 flagged the OPML response type and the feed test fixture’s interaction with the HTTP mocking guard.
Aligned the frontend OPML response type with the API counts and used the shared HTTP client factory with an in-memory transport in the regression fixture. The CI HTTP patch guard, WebUI typecheck, 26 backend tests, 12 frontend tests, Ruff, and scoped Bandit passed locally.
Independent review follow-up. Verify concurrent edits during OPML import and preserve alternate-feed discovery for HTML whose HTTP charset differs from UTF-8.
Independent review follow-up. OPML attachment now checks the exact source URL and type during the membership write. Preview retains the HTTP decoder for HTML feed discovery. Partial wizard retries reconcile newly created sources without treating reused records as owned. The feed validation test now matches the Watchlists CI shard. Verified 84 backend and 63 frontend tests, the live RSS/Atom/homepage import, the HTTP patch guard, Ruff and Bandit.
Setup retry follow-up. Track new source records separately from memberships added for reused sources. A dropped reused source should lose only the membership this setup created. Reuse the existing watchlist_sources relation, so no schema migration or new ADR is required.
Setup retry detachment verified. The single and bulk responses report whether each membership was just inserted. Partial and complete retries detach only a reused source membership created by setup, and the API preserves the source and its other memberships. Independent review verified the auth scope and repeatable writes. The OpenAPI fingerprint and generated path union were refreshed. Local verification passed 54 Watchlists tests and 73 UI tests.
Integrated dev commit 705b920627 to pick up workflow changes before merge queue admission. Reran the focused tests and typecheck on the combined head. OpenAPI paths were unchanged by the base update and the fingerprint was refreshed for the combined tree.
Renumbered from TASK-15942 during review of #4171 to avoid a task collision on dev under ADR-084.
Rebased #4171 onto 7acfc82bd9. Preserved the shared preview and URL validation, group selection and error handling. Regenerated the fingerprint and checked the one added API path and schema against generated dev. 124 Watchlists and Collections tests plus 54 UI tests passed. No new Ruff or non-assert Bandit findings. ESLint reported 115 warnings and no errors. TASK-15942 became TASK-16365.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Validate RSS and Atom documents before saving new Watchlists RSS sources, including OPML entries. Save valid feeds in a mixed import and return the reason for rejecting each invalid entry. The live import confirmed both publishers were saved and the homepage was rejected.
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
