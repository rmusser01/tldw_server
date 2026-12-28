---
id: TASK-17973
title: Phase 15 resolve federation and vector suite warnings
status: Done
labels:
- testing
- maintenance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Classify the 6022 Phase 14 pytest warnings, repair confirmed causes, preserve test coverage and document remaining external warnings. ADR required: no. Compatibility maintenance within existing contracts.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Account for warnings from federation, JWT and vector suites
- [x] #2 Verify fixes with regression coverage and no blanket filters
- [x] #3 Rerun Phase 14 selections and document remaining warnings
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Plan in IMPLEMENTATION_PLAN_phase15_warnings.md. Reproduce Phase 14 with pytest_warning_recorded and original seeds, preserve UTC representation and fixture cleanup behavior, rerun all three selections. ADR required: no. No change to persistence format, auth contract or test policy.
Phase 14 same-seed replay collected 6008 of the previous 6022 instances. Federation (2464940374) produced 5916 from 3885 migration clock reads, 999 SQLite migration writes, 936 MCP checks, 26 media probes, 49 collection timestamps, 8 last-login writes, 8 SQLite audit dates, two adapter model configs, one implicit asyncio loop, one pytest plugins option and one Passlib import. The previous run suppressed details so the 14 extra federation instances cannot be assigned. JWT (1659199205) reproduced all 45 including 41 audit resets, two model configs, the pytest option and Passlib. Vectors (4155662654) reproduced 47 from 33 SQLite audit dates, 12 health timestamps, the implicit loop and pytest option.
Temporary isolated Passlib 1.9.6 wheel overlay on the same UAT interpreter. A bidirectional synthetic round-trip with 1.7.4 verified the existing PBKDF2-SHA256 settings and mismatched passwords. No real credentials, DB migration or global SQLite adapter changes. Five regression failures before fixes and seven focused passes afterward. Auxiliary registry and audit tests surfaced schema field shadowing warnings outside the original selections.
Final strict-config selection using Python 3.12.13 with Passlib 1.9.6 overlaid from a temporary directory. Federation 86, JWT 24 including the new round-trip test, vectors 205. All 315 passed, no warnings, no skips or expected failures. Additional 24-test audit, workflow, MCP, cleanup and migration run passed with two pre-existing Pydantic schema field warnings. Tested aliasing in isolation. It changes explicit non-alias serialization, dict conversion and model_copy updates, so left those public fields intact. Ruff and Bandit had no findings on changed lines (test assertions excluded in Bandit), pre-existing findings elsewhere. Compileall, TOML and workflow extra field round-trips passed. Install refreshed dependencies when rebuilding. No deployment. IMPLEMENTATION_PLAN_phase15_warnings.md completed and retired.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Resolved every reproduced warning in the three Phase 14 selections by explicitly encoding UTC dates in SQLite, replacing deprecated clock, cleanup, audit and configuration APIs, using the auth service clock for federated sign-ins and requiring compatible Passlib 1.9.6 or later in the 1.x series. No warning suppression added.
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
