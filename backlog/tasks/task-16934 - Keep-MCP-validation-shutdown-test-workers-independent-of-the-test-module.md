---
id: TASK-16934
title: Keep MCP validation shutdown test workers independent of the test module
status: Done
labels:
- tests
- mcp
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Spawning a SIGTERM survivor imports the protocol validation test module and JSON Schema stack before signaling readiness. Worker startup failed across three runs before shutdown was exercised.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both SIGTERM survivors run without loading the validation test module or JSON Schema stack, including in the installed protocol test tree.
- [x] #2 Keep process spawning, all readiness and cleanup deadlines, termination behavior and reap assertions intact. Verify with #5517 and #5930.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment — no new ADR. Only test helpers change. Use the helper already copied to the independent test tree, keep production and release admission unchanged, then verify the real shutdown cases and combined suite.
Before the change, a clean interpreter loading the worker references also loaded the validation suite. With the change, the same probe loaded only the standalone helper for both workers. All 106 validation and release-copy checks passed in the repository and all 104 validation tests passed in the copied tree. The full combined run with #5517 and #5930 passed all 1,126 checks using the original seed 1675669190. Bandit reported identical findings with suppressions ignored. The Python guard, Ruff and shard checks passed. Mypy excludes these test files.
ADR required: no (test-only helper move; no production or architecture changes). Review fixes: moved _crash_worker and _hang_worker to mcp_unified_artifact_test_utils, hardened shutdown_workers fixture teardown, asserted exitcode==7 on crash outcomes, and added automated spawn isolation regression test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Move both SIGTERM survivor stubs to the existing standalone artifact test helper. The three shutdown tests scope the helper lookup to their own test directory so spawned workers can signal readiness without loading the validation suite or initializing the server. Keep all process, timeout, signal and reap assertions unchanged.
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
