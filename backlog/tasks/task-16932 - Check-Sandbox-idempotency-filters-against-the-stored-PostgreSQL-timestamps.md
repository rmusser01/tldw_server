---
id: TASK-16932
title: Check Sandbox idempotency filters against the stored PostgreSQL timestamps
status: Done
labels:
- tests
- sandbox
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The PostgreSQL fixture places rows 60 seconds before and after the reference time but looks for the earlier row in a ten-second window around the midpoint.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Verify exact list and count results for the earlier row, the empty midpoint and the later row with UTC Z timestamps.
- [x] #2 Check the separate #4763 usage integration with PostgreSQL and SQLite while preserving the storage implementation.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR assessment — no new decision. This test-only change leaves the existing service and database contracts unchanged. Reproduce on dev, fix the test, then verify the integration separately.
The original test failed on dev because it expected a row written 60 seconds earlier to be within ten seconds of the reference time. All 12 focused checks passed, followed by 23 with #4763 including SQLite and PostgreSQL. Bandit reported the same issue types and counts with suppressions ignored. The Python guard, Ruff and shard checks passed. Mypy excluded this test file.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Center the PostgreSQL list and count filters on each stored timestamp and check the empty interval between them. Both API calls now have exact expectations for all three UTC windows.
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
