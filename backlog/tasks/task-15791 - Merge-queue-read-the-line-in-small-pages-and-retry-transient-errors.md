---
id: TASK-15791
title: 'Merge queue: read the line in small pages and retry transient errors'
status: Done
assignee: []
created_date: 2026-11-30 04:10
labels:
- ci
- merge-queue
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Every merge-queue run on 2026-11-30 died before deciding anything: read_prs's GraphQL line query (100 PRs a page, each computing mergeStateStatus) took about 7 s with 171 open PRs into dev and failed with 'gh: HTTP 502' (jobs 141574629170, 141594139149, 141594138898). Nothing could land through the queue. Read the line 25 PRs a page (2 s), keep the 1000-PR cap, and retry a transient error on a page (see _transient) with a short backoff before failing the run.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 LINE_QUERY asks for LINE_PAGE_SIZE (25) PRs a page; the cap stays at 1000 open PRs
- [x] #2 A transient error on a line page is retried up to LINE_READ_ATTEMPTS times with LINE_RETRY_S waits; a non-transient error is not retried
- [x] #3 A line that stays unreadable still fails the run; REST paging is unchanged
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Acceptance criteria completed
- [x] #2 Tests or verification recorded
- [x] #3 Documentation updated when relevant
- [x] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [x] #5 Final summary added
- [x] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
PR #3831 head d0d94e2a9e2 shipped 25 PRs per page, 40 pages and three attempts with waits of 5 and 15 seconds. Verified it as the second parent of merge 00c040c967e on dev. The 1,000 limit applied at that merge. TASK-16474 raised it to 2,000 and #5868 (TASK-16548) removed the fixed limit while preserving cursor validation, small pages, retries and separate REST limits. On dev 46e5abacc51, python -m pytest -q -p pytest_asyncio.plugin tldw_Server_API/tests/CI/test_merge_queue*.py tldw_Server_API/tests/CI/test_required_checks*.py -rs passed 905 tests. One existing license dispatch test requires Bash 4+ and skipped locally on Bash 3. Record-only change, so no Python change requires a new Bandit scan. ADR required: no. ADR-063 and ADR-115 govern this queue.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Closed the small-page and retry work from #3831. The queue follows valid cursors through the final page and aborts on an unreadable page before writing.
<!-- SECTION:FINAL_SUMMARY:END -->
