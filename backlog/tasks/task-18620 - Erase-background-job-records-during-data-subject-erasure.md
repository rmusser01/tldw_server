---
id: TASK-18620
title: Erase background job records during data-subject erasure
status: In Progress
labels:
- jobs
- privacy
- admin
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Data-subject erasure removes notes, chats, media and embeddings but leaves the user's rows in the Jobs database, whose payloads, results, events, attachments and receipts can hold titles, URLs, prompts and excerpts. Add a background jobs category that runs before the content categories, deletes those rows and cancels running jobs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Erasing notes, chats, media or embeddings removes the user's active jobs, archive, events, attachments and receipts on SQLite and PostgreSQL
- [ ] #2 Other users' Jobs rows are unchanged
- [ ] #3 A running job is cancelled and leaves an emptied row that its worker can still read
- [ ] #4 A failed or interrupted erasure changes nothing and finishes when it is run again
- [ ] #5 A test fails when a Jobs table with an owner column is not covered
- [ ] #6 Both admin screens offer the category and explain that running jobs are cancelled
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/374-data-subject-erasure-of-background-jobs.md. Reason: sets a durable rule for privacy, persistence and running jobs. Plan: Docs/superpowers/plans/2026-12-29-dsr-background-jobs-erasure.md
Lands after TASK-18590 (PR 6102), which changes the same request service.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
