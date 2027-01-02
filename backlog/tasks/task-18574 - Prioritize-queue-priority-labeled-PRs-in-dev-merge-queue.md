---
id: TASK-18574
title: Prioritize queue:priority labeled PRs in dev merge queue
status: Done
labels:
- ci
- merge-queue
references:
- tldw_Server_API/tests/CI/test_merge_queue_batch_actions.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Allow armed PRs carrying the queue:priority label to sort ahead of normal FIFO order in Helper_Scripts/ci/merge_queue.py (and automatically merge_queue_batch.py) while preserving FIFO ordering within priority and non-priority tiers. ADR required: no (extends existing ADR-063/ADR-111 in-repo merge queue line ordering with an opt-in label without changing branch protection, token model, or required gates).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PR_FIELDS fetches labels and PrState parses them safely
- [x] #2 line_of sorts queue:priority PRs ahead of normal PRs while preserving (armed_at, number) FIFO within each tier
- [x] #3 Unit tests cover priority ordering, GraphQL parsing, and batch planning integration
- [x] #4 Docs/Development/CI_REQUIRED_GATES.md documents queue:priority usage
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Pre-push review (a1853aa5) addressed: added batch planning priority test in test_merge_queue_batch_actions.py, fork/bot priority exclusion assertions in test_merge_queue_rules.py, null/malformed label parsing assertions in test_merge_queue_actions.py, bumped PR_FIELDS labels(first: 100), clarified eviction/re-arm retention in CI_REQUIRED_GATES.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Added opt-in queue:priority label support to Helper_Scripts/ci/merge_queue.py (PR_FIELDS, PrState.labels, _parse_pr, line_of) so urgent armed PRs sort ahead of normal FIFO order while preserving (armed_at, number) FIFO within priority and non-priority tiers (and feeding merge_queue_batch.py automatically). ADR required: no (extends ADR-063/ADR-111 line ordering without changing gates or token model). Verified: pytest --noconftest tldw_Server_API/tests/CI/test_merge_queue_*.py (808 passed, 1 skipped), ruff/mypy diff-ratchets (0 findings), guard_python_suppressions_and_todos.py (pass), Bandit (0 findings).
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
