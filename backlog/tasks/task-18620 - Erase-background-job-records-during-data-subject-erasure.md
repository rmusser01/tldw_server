---
id: TASK-18620
title: Erase background job records during data-subject erasure
status: Done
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
- [x] #1 Erasing notes, chats, media or embeddings removes the user's active jobs, archive, events, attachments and receipts on SQLite and PostgreSQL
- [x] #2 Other users' Jobs rows are unchanged
- [x] #3 A running job is cancelled and leaves an emptied row that its worker can still read
- [x] #4 A failed or interrupted erasure changes nothing and finishes when it is run again
- [x] #5 A test fails when a Jobs table with an owner column is not covered
- [x] #6 Both admin screens offer the category and explain that running jobs are cancelled
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/374-data-subject-erasure-of-background-jobs.md. Reason: sets a durable rule for privacy, persistence and running jobs. Plan: Docs/superpowers/plans/2026-12-29-dsr-background-jobs-erasure.md
Lands after TASK-18590 (PR 6102), which changes the same request service. The resolved merge is the local branch claude/jobs-erasure-on-sync.
Work that waits outside the Jobs database is covered too: Redis embeddings stages and the archive upload reconciler stop only on a cancelled row, so the erasure keeps an emptied row for those jobs. Staged uploads, reading-import files, embedding chunk files and audiobook checkpoints are removed.
Known gaps are listed in ADR-374: jobs_audit.db, text in the embeddings Redis streams, audio pipeline temporary files, and the embeddings compose file, whose workers do not share the Jobs database of the API.
Verification: erasure tests 45 passed on SQLite and PostgreSQL. Full Jobs suite (RUN_JOBS=1, both databases) 4472 passed, embeddings suites 945, ingestion, admin and erasure suites 752. The failures were rerun: five fail the same way on base 6271160da0b (test_jobs_batch_renew_routing twice, test_retry_admission_fixture_registration, test_review_findings_hardening, test_attempt_recovery), the others passed alone, and 14 PostgreSQL errors came from the local test database name and passed with another one. Admin screen tests 8 and 13 passed, the shared screen only with longer time limits on the loaded Mac. Ruff, mypy ratchet, Bandit and the static lint suite report nothing new. On the trial merge the request and Sync erasure tests and both screens pass. Opus review has no open findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Data-subject erasure has a background_jobs category. Erasing notes, chats, media or embeddings selects it automatically and runs it first. It deletes the user's rows from every owner table of the Jobs database, on SQLite and PostgreSQL, in one transaction. Running jobs are cancelled and keep an emptied row. A failure stops the erasure before the content categories, and every retry repeats the step. Requests recorded before this change are refused with a request to record them again. Both admin screens show the category.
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
