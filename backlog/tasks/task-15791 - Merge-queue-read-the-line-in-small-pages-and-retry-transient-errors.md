---
id: TASK-15791
title: 'Merge queue: read the line in small pages and retry transient errors'
status: To Do
assignee: []
created_date: '2026-11-30 04:10'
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
- [ ] #1 LINE_QUERY asks for LINE_PAGE_SIZE (25) PRs a page; the cap stays at 1000 open PRs
- [ ] #2 A transient error on a line page is retried up to LINE_READ_ATTEMPTS times with LINE_RETRY_S waits; a non-transient error is not retried
- [ ] #3 A line that stays unreadable still fails the run; REST paging is unchanged
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
