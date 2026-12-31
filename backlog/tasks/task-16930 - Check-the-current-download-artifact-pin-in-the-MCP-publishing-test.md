---
id: TASK-16930
title: Check the current download artifact pin in the MCP publishing test
status: Done
labels:
- tests
- mcp
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The package boundary assertion still expects the earlier action revision after TASK-16441 updated the publish workflow in 0dbfd70b0b8. Match the current exact SHA while preserving the trusted publishing checks.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify the exact pinned download action without changing any workflow, credential, permission or publish assertion.
- [x] #2 Verify the unchanged adjacent contracts and the combined draft with the repaired test.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced on dev at 2d889eb3534 and the #5517 integration. ADR required: no. The release workflow and trusted publisher contract remain unchanged.
The previous pin assertion failed on unchanged dev. All 52 package boundary tests passed with the corrected assertion. The separate #5517 trial passed 1,125 of 1,126 tests. The one remaining failure was a worker readiness timeout in test_gateway_protocol_validation.py. That draft remains on hold. Bandit reported identical findings with suppressions ignored. The Python guard, Ruff and shard checks passed. Mypy excluded this test file.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Check the exact download-artifact v8.0.2 commit selected by 0dbfd70b0b8. Preserve the trusted publisher, permissions, credential exclusions and step ordering. No release workflow changes.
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
