---
id: TASK-18349
title: Fall back to pinned merge-update when GitHub rebase returns base changed
status: Done
labels:
- ci
- merge-queue
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
GitHub's GraphQL updatePullRequestBranch(updateMethod: REBASE) frequently fails with 'base changed' on clean BEHIND PRs targeting dev. Helper_Scripts/ci/merge_queue.py only falls back to MERGE_UPDATE_MUTATION on PullRequest::RebaseConflictError, leaving 'base changed' to stall the queue and falsely evict healthy PRs after 10 minutes. Treat 'base changed' on REBASE the same as RebaseConflictError so the queue falls back cleanly to a pinned merge-update.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Helper_Scripts/ci/merge_queue.py falls back to MERGE_UPDATE_MUTATION when REBASE_MUTATION fails with 'base changed' on a non-conflicting PR
- [x] #2 DIRTY conflicts, head moves, and workflow permission refusals keep their existing eviction/stand-down behavior
- [x] #3 Unit tests in tldw_Server_API/tests/CI/test_merge_queue_actions.py cover 'base changed' fallback and pass alongside all merge_queue CI tests
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no (governed by ADR-063 and TASK-15702, which already authorize pinned merge-update fallback on dev). Updated Helper_Scripts/ci/merge_queue.py to treat GitHub GraphQL REBASE 'base changed' errors as a pinned MERGE_UPDATE_MUTATION fallback trigger while preserving DIRTY conflict eviction, head/enrollment stand-down, UNKNOWN settle/defer, workflow refusal eviction, and merge-update-failed strike handling. Documented in Docs/Development/CI_REQUIRED_GATES.md and covered by 4 new unit tests in test_merge_queue_actions.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added REBASE_BASE_CHANGED fallback to Helper_Scripts/ci/merge_queue.py so GitHub GraphQL REBASE 'base changed' errors fall back to a pinned MERGE_UPDATE_MUTATION instead of stalling and falsely evicting healthy behind PRs. Verified with full merge_queue CI suite, ruff/mypy ratchets, suppression guard, Bandit (0 findings), and Carbon code review (APPROVE).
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
