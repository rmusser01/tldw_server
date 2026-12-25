---
id: TASK-16954
title: Phase 17 format schema modules and verify full repository suites
status: Done
labels:
- testing
- maintenance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix remaining formatting, exercise full test selections with warning diagnostics, triage confirmed failures and document residual scope. ADR required: no. No change to module boundaries or test policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Correct schema formatting and check compatibility
- [x] #2 Run repository suites and classify failures and warnings
- [x] #3 Verify fixes and record remaining coverage and blockers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan IMPLEMENTATION_PLAN_phase17_suite.md. ADR required: no. Reproduced I001 and reformat diffs in both schema modules. Ruff check and format clean after fixes. Running root pytest with both configured testpaths, local CI defaults and six xdist workers, and three Vitest selections.
Stage 1 complete. Ruff check and format clean for both Phase 16 modules, no differences in four model snapshots. Initial full pytest failed worker collection due to randomized IDs in ten modules. Replaced random parameter literals and sorted claim types. Six-worker full rerun passed collection. Parallel admin and shared UI follow-ups tracked in TASK-16955 and TASK-16956.
Go tests and all 95 Swift tests passed. Ancillary pytest passed 895 with three skips. After UTC fixes, the mock, scheduler and migration subset passed 195 with one configuration skip. Phase 17 focused reruns cleared a streaming deadline failure, research socket teardown leaks, the STT worker startup deadline and the Unicode property generation check. Database and lifecycle fixes verified in focused tests. Bandit and Ruff show no findings on new Python lines. Full default pytest still active.
Backend checkpoint: 380 passed, one existing optional skip, zero warnings in the combined regression run. Startup, mock transport, timestamp compatibility, stable test discovery, synchronization and typed response regressions covered. All 241 preflight tests pass with a restrictive parent log level and all 11 readiness health tests pass. Bandit and Ruff on changed Python sources had no changed-line findings. Full repository run remains in progress.
Restored required backend CI coverage for three RAG tests and restricted asyncio markers to coroutine tests. Added strict MCP legacy decimal and timestamp serialization coverage. The fresh strict run passed all 215 workflow tests, 10 retrieval owner cases and 212 gateway checks. Of 204 regex checks, 200 passed including both expected stdlib nested-set warnings. Failures vary with high host contention. Keep runtime limits intact. Jobs failure timestamp cleanup in progress.
Traced 11 config failures to local dotenv reads after fixture setup. Isolated both the config loader and AuthNZ paths. All 179 configuration cases and three VN request validation tests passed with warnings as errors. Jobs failure timestamps now preserve naive UTC formats without utcnow. All 225 Jobs and regex retry selections except one 100ms regex timeout and the VN status deprecation passed, VN fixed and verified. Reproduced chat preflight tests expiring before their iterator even started. Inject the clock for metadata and reserve startup time for blocked-operation test fixtures.
After concurrent PostgreSQL disconnects, found both local test bootstraps force-removing the shared server on a failed probe. Two mocked regressions failed on the removal command. Both bootstraps now start or create without removal and pass credentials through the subprocess environment. Two mock regressions and all four previously failing live fixture cases passed. Full-suite workers predate this change. Updated the relocated Watchlists selector import assertion, which passed. A separate regex substitution test timed out only on retry.
Results on the branch merged with dev 2c1e60c1918 (2026-12-25). The two-day backend run left 156 failures that dev did not have; every one was fixed or shown to be load only, and 97 also failed on dev. The regression of 540 database, claims and media files ended with 30 failures, the same 30 on dev 3a22716db85. PostgreSQL row security had hidden rows from cluster rebuilds, cascade deletes, file cleanup, quota counts, upgrades, startup repairs and claims saving; all fixed with restricted-role tests. Two reviews done, all findings fixed or recorded.
Known remainder: the failures shared with dev (PR 5976 and PR 5980 repair part of them); tldw_profile_core missing in child processes and passlib 1.7.4 in the local venv (needs 1.9.6); two wheel and slides library version gaps; about 25,000 warnings, mostly datetime.utcnow. Follow-ups: TASK-17745, TASK-17890, TASK-17891.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Formatting fixed, all backend and interface suites run, and every failure fixed or explained against dev. No known failure is caused only by this branch. Bandit reports no findings on the last database and claims changes. Nothing was checked on a production deployment.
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
