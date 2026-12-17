---
id: TASK-16474
title: Read the complete dev merge queue beyond 1,000 open PRs
status: Done
labels:
- ci
- merge-queue
- backend-audit
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The TASK-15721 burn-down left 1,024 open PRs targeting dev. The queue stopped before selecting a candidate at page 40 on run 49783252658. Keep the small pages and bounded failure behavior introduced with TASK-15791, giving the current queue sufficient headroom.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read through page 41 with more than 1,000 PRs, including an armed candidate on the last page.
- [x] #2 Retain bounded failure without decisions or writes when a page is unreadable or the list still exceeds the limit.
- [x] #3 Preserve page size, retries, REST limits and queue eligibility. Verify the complete queue test suite and document the operational limit.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/063-in-repo-merge-queue.md and Docs/ADR/111-merge-queue-batching.md continue to govern admission and landing. Only the GraphQL read budget changes. Plan in /private/tmp/tldw-batch94.s6zFfNVS/queue/IMPLEMENTATION_PLAN_queue_pages.md.
The 1,024 and 2,000 PR cases reproduced the partial-list failure. Both now find the only armed candidate. The 2,001 PR test stops without writes. Read-only validation using read_prs with only LINE_QUERY enabled returned 1024 distinct live dev PRs in 41 pages, ending with hasNextPage false. No queue action was executed.
Ran python -m pytest -q tldw_Server_API/tests/CI/test_merge_queue*.py. All 789 runnable tests passed. One license dispatch test requires Bash 4 or newer and this host has Bash 3. No new Ruff or Bandit findings apart from test assertions. Updated Docs/Development/CI_REQUIRED_GATES.md. The running workflow reads dev, so an owner must resolve the current queue blockage before the queue can use this change.
Published for review in https://github.com/rmusser01/tldw_server/pull/5818. Pre-commit and the complete local fast tier passed on 7fcb2883ff. The queue still runs the dev revision until this change is adopted.
Queue integration review for #5818 reproduced a duplicate ID when combined with the older queued #5789. Renumbered this newer task to TASK-16474. The runtime change is still only the pagination bound. Updated the queue timeout test comment to distinguish the modeled ten pages from the actual read limit.
All 790 queue tests passed under Bash 5.3.20, including the license dispatch case, final-page retrieval and overflow refusal. The pagination logic and tests from 48ec0f6d603 are unchanged. The task ID collision with #5789 is resolved. Standalone mypy reports the same 26 diagnostics as dev, and both Ruff warnings in test_merge_queue_actions.py also match dev.
After #5821 landed, integrated dev 021cd350031. Review confirmed that only the page budget changes and the refusal on incomplete reads still prevents writes. All 790 queue tests including the Bash 5 dispatch case and 15 task checks passed together. GitHub runs the revised workflow once this PR lands in dev.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The queue now reads up to 80 pages of 25 open PRs. It finds the last candidate at 1,024 and 2,000 PRs and refuses to act on a partial list at 2,001. Page size, retry handling, REST limits and ordering are unchanged.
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
