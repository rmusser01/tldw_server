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
ADR required: no. Docs/ADR/155-watchlists-creation-boundaries.md (proposed) describes report scope. No new API, persistence or scheduling ownership.
Plan IMPLEMENTATION_PLAN_watchlists_16349.md. Reproduce mobile scope mismatch and fix the selection handoff. Confirm input IDs in browser requests.
Completed all four stages. Docs/Design/2026-12-11-watchlists-creation-remediation.md records the tested scope. Replayed 12 selected vs 2 queued at 390px, confirmed only IDs 1–12 in the submitted request and verified page-two return. Alert hints and report link reached 14.36:1 in the dark fixture. 11 Chromium and 263 focused Vitest cases passed. Verified 84 locale mirror entries, scoped TypeScript, git diff check and production ESLint (no errors, 89 warnings on unchanged lines). Bandit ran on touched directories, no applicable Python in this frontend-only change.
The duplicate guard applies within the same client and account while matching requests are pending. Browser tests use mocked routes. Human first-click and assistive technology testing, native translation review and real delivery remain unverified. The full paired evaluation was not rerun.
Integrated TASK-16345, TASK-16346, TASK-16348 and TASK-16349 onto dev in codex/watchlists-creation-ux-16349. ADR assessment for Docs/Design/2026-12-11-watchlists-creation-remediation.md: ADR-141 governs the five tabs and ADR-069 governs regenerated API types. Proposed ADR-155 covers draft ownership and provenance. No further ADR required. Verified 44 backend tests, 110 report, 35 alert and 158 briefing and setup tests, and focused TypeScript compilation. Bandit reported only the existing B105 comparison to completed in Watchlists_DB.py.
Draft PR https://github.com/rmusser01/tldw_server/pull/4938 targets dev. All 128 Watchlists accessibility and 61 scale tests passed. Navigation, saved views, item selection, service, store and locale suites passed 156 tests across the initial run and two corrected suites. Draft and source tests passed 13 cases. Chromium passed 10 workflows initially and the remaining 390 px case on targeted rerun after matching the expanded Reports accessible name. Intercepted requests confirmed IDs 1–12. ESLint reported no errors or warnings on added UI lines.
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
