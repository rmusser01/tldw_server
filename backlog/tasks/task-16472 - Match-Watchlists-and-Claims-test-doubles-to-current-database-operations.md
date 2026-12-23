---
id: TASK-16472
title: Match Watchlists and Claims test doubles to current database operations
status: In Progress
labels:
- testing
- watchlists
- claims
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Restore the existing backend pinning and PostgreSQL full-text search regression checks on dev without changing production behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read tags using source IDs and verify the original backend serves all reads.
- [x] #2 Verify the ownership lookup precedes creation and the same backend and transaction publish the source and membership.
- [x] #3 Exercise Claims updates through the transaction connection and refresh PostgreSQL search only on a text change.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test-only repair for dev and the suites touched by #5003 and #5021. ADR assessment complete. No new decision is needed because the tests follow current database contracts. Reproduce on unmodified dev, repair the two fixtures, then run both suites on dev and the combined drafts.
Confirmed all three failures on dev 1aeefe75e02 before test edits.
36 tests passed on the repair. All 55 passed with #5003 and #5021 and their current imports. Recheck import sorting on #5021 after integration since it removes the only use of sqlite3. Ruff passed on the repair and Bandit reported only B101 test assertions. No runtime, API or documentation changes. No skipped checks. Awaiting merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored test coverage of source tags, owner lookup and atomic membership on the original backend. Verified that the PostgreSQL search update shares the transaction and only runs on a text edit.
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
