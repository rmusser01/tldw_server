---
id: TASK-16521
title: RPG - Repair the backend mypy failures and verify PR 5832
status: Done
labels:
- rpg
- ci
- backend
dependencies:
- TASK-16513
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Trace the failed changed-module type check from the current PR branch through its API, persistence, MCP and RPG boundaries. Preserve behavior, fix the underlying typing and rerun the PR checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Reproduce the mypy regression against the PR base and fix it without relaxing type checks or contracts.
- [x] #2 Validate targeted behavior, rerun the static gates and inspect the updated GitHub checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR https://github.com/rmusser01/tldw_server/pull/5832. Original failing job https://github.com/rmusser01/tldw_server/actions/runs/49970876926/job/154029012846 at 7f07bfceebf. ADR required: no new decision. Follow the existing differential gate under ADR-324.
Plan for PR 5832. Reproduce the CI ratchet on the exact PR snapshot in a lightweight Python 3.12 environment. Correct loss of types in the RPG adapters, persisted data and worker exception tuple with regression coverage. Validate the merged changes with the CI command, runtime tests, Bandit and the new PR checks. No change to ADR-324 or CI policy.
Reproduced all eleven mypy regression groups across eight files at 7f07bfceebf using Python 3.12.13 with mypy 1.20.1 and Ruff 0.15.10. The lightweight CI environment lacks framework stubs. Use typed constructors for dict-backed commands and responses, type the command registry, annotate validated data and worker exception classes, and separate recap and rule iteration. Invalid membership and roll receipt shapes now fail before use. Both regression tests failed before and passed afterward. Local CI comparison against 681cfa9523d passed for 39 mypy modules and 71 Ruff files with zero new findings. All 117 architecture checks and 428 RPG, worker and polling tests passed. Final HTTP and MCP rerun passed all 78 tests. Scoped formatting, compilation and changed-line Bandit passed. No gate changes, new dependencies, skips or changes to successful API responses. Monitor the push-triggered backend job under the PR Checks tab. PR https://github.com/rmusser01/tldw_server/pull/5832.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored static types at the RPG and worker boundaries and guarded stored grants and roll receipts. Preserved the diff gate under ADR-324 and the existing success contracts.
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
