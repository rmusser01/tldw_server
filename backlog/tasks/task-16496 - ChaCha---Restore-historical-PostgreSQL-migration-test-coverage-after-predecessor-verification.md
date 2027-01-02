---
id: TASK-16496
title: ChaCha - Restore historical PostgreSQL migration test coverage after predecessor
  verification
status: Done
labels:
- postgres
- tests
dependencies:
- TASK-16493
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-16493 expanded checks exposed stale v52 and v61 routing doubles at the v99 predecessor query and additional failures in the historical migration suite. Isolate baseline failures and repair relevant coverage without weakening product verification.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Exercise historical migration paths and the current predecessor check with the correct fixtures.
- [x] #2 Rerun affected PostgreSQL tests and record any distinct issues.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test maintenance for existing bootstrap rules. No new ADR.
The v52/v61 doubles fail at verify_postgres_predecessor, before the installation fast path. Match the v62/v64 tests by targeting just the historical version they exercise. Check any further failures in the expanded suite.
Seven historical dispatch tests now pass. The current v61-to-head contract includes scope_epoch=0. The original suite saw a whole-row mismatch. A combined run under load then hit the existing 30 s pytest timer in sequence repair, and an isolated run reached the v79 migration before the same deadline. The v62/v64 fixtures pin historical versions and v77 runs direct dispatch. Verify the real full upgrade after the WebUI and live activity stop, retaining the original 30 s timer. Check that all historical columns and new metadata are exact.
Validated the installed catalog and preserved scope_epoch=0 explicitly. The v61-to-current test passed within its unchanged 30 s test timer once the real replay finished. The v77 dispatch test now calls the schema dispatcher directly, avoiding the unrelated auxiliary-table SQL probe on an in-memory double. All 51 cases in the final rerun passed, including all 20 previously failing cases. No new Bandit findings and Ruff passed. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored routing and row-preservation tests for historical migrations without weakening production schema checks.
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
