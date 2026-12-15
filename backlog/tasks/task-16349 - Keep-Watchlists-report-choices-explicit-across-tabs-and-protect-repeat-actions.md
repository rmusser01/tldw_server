---
id: TASK-16349
title: Keep Watchlists report choices explicit across tabs and protect repeat actions
status: Done
labels:
- ux
- watchlists
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Act on the paired 96-session evaluation of 5d7382d6c7. Resolve F04, F05, F20 and improve F10, F13 and F08 in the web UI.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Offer checked and queued sources and show the count at submission
- [x] #2 Improve dark contrast, wrap match explanations and prioritize rule creation
- [x] #3 Prevent duplicate pending runs and retries and expose scheduling time
- [x] #4 Verify with regression tests and document remaining scope
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/307-watchlists-creation-boundaries.md (proposed) describes report scope. No new API, persistence or scheduling ownership.
Plan IMPLEMENTATION_PLAN_watchlists_16349.md. Reproduce mobile scope mismatch and fix the selection handoff. Confirm input IDs in browser requests.
Completed all four stages. Docs/Design/2026-12-11-watchlists-creation-remediation.md records the tested scope. Replayed 12 selected vs 2 queued at 390px, confirmed only IDs 1–12 in the submitted request and verified page-two return. Alert hints and report link reached 14.36:1 in the dark fixture. 11 Chromium and 263 focused Vitest cases passed. Verified 84 locale mirror entries, scoped TypeScript, git diff check and production ESLint (no errors, 89 warnings on unchanged lines). Bandit ran on touched directories, no applicable Python in this frontend-only change.
The duplicate guard applies within the same client and account while matching requests are pending. Browser tests use mocked routes. Human first-click and assistive technology testing, native translation review and real delivery remain unverified. The full paired evaluation was not rerun.
Integrated TASK-16345, TASK-16346, TASK-16348 and TASK-16349 onto dev in codex/watchlists-creation-ux-16349. ADR assessment for Docs/Design/2026-12-11-watchlists-creation-remediation.md: ADR-141 governs the five tabs and ADR-069 governs regenerated API types. Proposed ADR-307 covers draft ownership and provenance. No further ADR required. Verified 44 backend tests, 110 report, 35 alert and 158 briefing and setup tests, and focused TypeScript compilation. Bandit reported only the existing B105 comparison to completed in Watchlists_DB.py.
Draft PR https://github.com/rmusser01/tldw_server/pull/4938 targets dev. All 128 Watchlists accessibility and 61 scale tests passed. Navigation, saved views, item selection, service, store and locale suites passed 156 tests across the initial run and two corrected suites. Draft and source tests passed 13 cases. Chromium passed 10 workflows initially and the remaining 390 px case on targeted rerun after matching the expanded Reports accessible name. Intercepted requests confirmed IDs 1–12. ESLint reported no errors or warnings on added UI lines.
Rebased #4938 onto ac6f2d0aa4. Resolved the API fingerprint and the ADR index, moved the overlapping proposed decision to ADR-307 and repaired the published review link. The strict docs build also needed the separate unpublished ADR-157 fix in the verification copy. Extracted report selection to keep create_output within its 905-line limit. The quota test now intercepts actual session storage on Node 26 and verifies no data was stored. Passed 44 backend tests, 260 UI tests, scoped ESLint, canonical fingerprint and path checks. No new Ruff or Bandit findings. Keep in draft for Stage 5 smoke, live delivery, extension parity and assistive technology checks.
Rebased #4938 onto 121f3a9aaf. Preserved handoff pagination, saved reading preferences and article preview. Kept the typed report result and the shared source conflict handling. ADR-141 and ADR-069 still apply. ADR-307 remains proposed. Passed 273 UI tests across 23 suites, 44 backend tests, TypeScript, scoped ESLint and fresh OpenAPI path and fingerprint checks. Ruff added no diagnostics and Bandit flagged only added test assertions. Still draft for Stage 5 browser and live delivery evidence, extension parity and assistive technology checks.
Rebased #4938 onto a0862536aa. Kept all current ADR entries, with only proposed ADR-307 added. Reviewed report identity and scope validation and private delivery defaults. Verified the one new alert preview route, regenerated fingerprint and passed both drift checks. All 44 backend and 260 UI checks passed in this run. The full frontend typecheck and ESLint for 51 touched files passed against the unchanged baseline of 85 pre-existing Watchlists service casts. No new Ruff or non-assert Bandit issues. Draft retained pending the documented Stage 5 browser, live delivery, extension and assistive technology checks.
PR #4938 CI follow-up on 2026-12-13. All executed checks passed at 7f0da6dbc0 and there were no review threads. Merged dev 3121c082ac into the unarmed draft branch to resolve the OpenAPI snapshot conflict. Regenerated with Python 3.12 under ADR-069. Both drift checks, 44 Watchlists backend tests and git diff --check passed. The only added route over dev is the alert rule preview. Bandit excluding test assertions reported the existing B105 status comparison at Watchlists_DB.py line 116. Corrected the PR description to reference ADR-307 and recorded the requester’s summary waiver. No new architecture decision.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Require an explicit choice between selected and queued updates, show the count at submission and restore the selected page on return. Improve dark contrast and rule discovery, display full match behavior, protect pending actions and add time presets with a visible time zone.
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
