# ADR-374: Data-subject erasure of background jobs

**Status:** Accepted
**Date:** 2026-12-29
**Backfilled from:** not backfilled
**Decision owner:** rmusser01 (chose what is deleted, what happens to running jobs and the automatic selection on 2026-12-29)
**Related task:** TASK-18620
**Related spec/plan:** `Docs/superpowers/plans/2026-12-29-dsr-background-jobs-erasure.md`

## Decision

Erasing a user's notes, chats, media or embeddings also erases the user's rows in the Jobs database, as a
`background_jobs` category that runs before the content categories.

## Context

Job payloads, results, events, attachments and receipts can hold titles, URLs, prompts and excerpts. Finished jobs are
kept until an operator turns pruning on. Erasure did not touch them. A running job can also save new content after the
content stores were erased. Workers learn about a cancellation by reading their job's row. The media worker treats a
missing row as "not cancelled" and carries on.

1. **Selection and order.** An erasure that selects notes, chats, media or embeddings also selects `background_jobs`,
   which runs before them. It can be selected alone. If it fails, no content category runs. Every run until the request
   completes repeats it and those categories, because a job may have saved something in between. Reported counts keep
   their first value.
2. **Deleted.** Queued, finished, failed, cancelled and quarantined jobs, the archive, events, attachments, dependencies,
   idempotency and resource receipts, media upload cancellations, workflow roots with their receipts, and staged upload
   files that only the job row names. Nothing is kept for audit: job statistics lose these entries. Billing reads only
   jobs that are running, so it is unaffected. The user's daily job count starts again.
3. **Running jobs.** They are cancelled at once and lose their lease, so progress and results are refused. The row stays,
   emptied to a fixed list of columns, so that the worker sees the cancellation. A column added later is blanked unless
   it is put on that list. A claimed job that was cancelled in the last day is treated the same way, because its worker
   may not have looked yet. A slides job also keeps its idempotency key, a keyed digest its worker needs. A later
   erasure or normal pruning removes emptied rows.
4. **One transaction.** Rows change together or not at all, so an interrupted erasure can be run again. On PostgreSQL the
   erasure checks that the row-security scope is set, and fails otherwise. Hidden rows would look like a finished erasure.
5. **Named tables.** The tables are listed in code, because a PostgreSQL Jobs database can share its schema with content
   stores that also have an owner column. A test fails when a Jobs table with an owner column is not on the list. The two
   workspace vector tables of PR 5993 are already listed.
6. **Jobs without an owner** belong to the account of a single-user server and are erased with it, except admin webhooks.
   On a multi-user server they stay.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Blank finished jobs and keep the rows | Keeps a record of what the user did and when, for statistics only. |
| Delete running jobs too | The media worker would not notice and would save the content after the erasure. |
| Wait for running jobs to finish | A job can run for hours or hang, and it would keep adding content. |
| Find tables by their owner column | Could delete from another store in a shared PostgreSQL schema. |
| Leave jobs as a choice the admin must tick | An admin could erase media and leave its titles and URLs readable. |

## Consequences

- Erasing only chats also cancels the user's running media jobs.
- Requests recorded before this change that would leave job copies behind are refused with a message to record a new one.
- A worker in the middle of a step can still save the output of that step. Running the erasure again removes it.
- Not covered: jobs created while the erasure runs, a worker that kept running after its job was given to another worker,
  Slack and Discord jobs recorded under an outside user id, attachments whose job was pruned earlier, the optional
  `jobs_audit.db`, copies in domain stores without an erasure category, and backups.

## Follow-up

Erase the user's entries in `jobs_audit.db`, which exists when `JOBS_AUDIT_ENABLED` is on.
