---
id: TASK-16989
title: Repair fourteen tests failing on dev
status: Done
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fourteen tests fail on dev b2cc4bcd42d and GitHub's required checks do not run them: three Watchlists endpoint tests, one Watchlists storage test, one Workspace rate-limit contract test, eight AuthNZ migration tests and one Watchlists browser journey. Repair each cause without skipping or weakening a test.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the fourteen tests passes for its original reason, with no skip, xfail or removed assertion
- [x] #2 The broken-template and empty-configuration failures are checked for product defects before any test changes
- [x] #3 Neighbouring tests in the touched areas still pass
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All fourteen were outdated tests, not product defects. (1) Broken template: dev 27ecab85307 deliberately returns 400 template_render_failed and saves nothing; the older test still expected the raw template as output. (2) Empty configuration: load_comprehensive_config always returns a ConfigParser or raises, and 948686840c9 stopped swallowing errors, so the None stub was an impossible input; it is now an empty ConfigParser. (3) OPML export gained watchlist_id: direct calls now pass it and the stub accepts it. (4) Workspace rate-limit contract: read HTTP methods from APIRoute only, since the router now has a WebSocket route. (5) Eight AuthNZ migration tests: cut-down databases claimed versions 89 to 99 without the MCP Hub tables from migrations 56 and 61, which migration 113 needs. Built those tables in the fixtures; a skip in migration 113 would record it as applied without its revision triggers. (6) Browser journey: the button is now named Run Morning Brief now.
ADR: not required, test-only change. Bandit: 137 test assertions and one existing dummy password, nothing in product code. Not covered: dev has other failing tests outside these fourteen.
Verification: 73 tests in the changed files pass; neighbouring Watchlists 1261 passed, 5 skipped, 1 timing failure (test_watchlists_runs_scale_endpoints_within_budget) under heavy local load that passes alone; 163 AuthNZ migration and RBAC tests pass; the browser journey passes against a local server and web app. Suppression, ruff and mypy checks pass.
2026-12-25: merged dev at 02a831111ef. PR #5799 had already landed the same broken-template repair, so test_pipeline_edge_cases.py now matches dev exactly and this PR no longer changes it. The remaining changed server test files and test_pipeline_edge_cases.py pass (73 passed).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Updated fourteen outdated tests that failed on dev. No product code changed and no test was skipped or weakened.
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
