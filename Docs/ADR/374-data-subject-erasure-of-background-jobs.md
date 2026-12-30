# ADR-374: Data-subject erasure of background jobs

**Status:** Accepted
**Date:** 2026-12-29
**Backfilled from:** not backfilled
**Decision owner:** rmusser01 (chose what is deleted, what happens to running jobs, the automatic selection and the deletion of failed embeddings messages on 2026-12-29)
**Related task:** TASK-18620, TASK-18660 (points 8 to 10)
**Related spec/plan:** `Docs/superpowers/plans/2026-12-29-dsr-background-jobs-erasure.md`

## Decision

Erasing a user's notes, chats, media or embeddings also erases the user's rows in the Jobs database, as a
`background_jobs` category that runs before the content categories.

## Context

Job payloads, results, events, attachments and receipts can hold titles, URLs, prompts and excerpts. Finished jobs are
kept until an operator turns pruning on. Erasure did not touch them. A running job can also save new content after the
content stores were erased. Most workers learn about a cancellation by reading their job's row. The media worker treats
a missing row as "not cancelled" and carries on. The embeddings pipeline can also run from Redis Streams: the message
carries the text, and its workers never looked at the job at all.

1. **Selection and order.** An erasure that selects notes, chats, media or embeddings also selects `background_jobs`,
   which runs before them. It can be selected alone. If it fails, no content category runs. Every run until the request
   completes repeats it and those categories, because a job may have saved something in between. Reported counts keep
   their first value.
2. **Deleted.** Queued (except point 4), finished, failed, cancelled and quarantined jobs, the archive, events,
   attachments, dependencies, idempotency and resource receipts, media upload cancellations, and workflow roots with
   their receipts. Files that nothing would clean up once the jobs are gone go too: staged media and reading-import
   uploads, embedding chunk files and audiobook checkpoints. Nothing is kept for audit: job statistics lose these
   entries. Billing reads only jobs that are running, so it is unaffected. The user's daily job count starts again.
3. **Running jobs.** They are cancelled at once and lose their lease, so progress and results are refused. The row
   stays, emptied to a fixed list of columns, so that the worker sees the cancellation. A column added later is blanked
   unless it is put on that list. A claimed job that was cancelled in the last day is treated the same way, because its
   worker may not have looked yet. Every later attempt empties the row again, in case the worker wrote to it. The
   payload becomes an empty object, which pruning and several workers require. A slides job also keeps its idempotency
   key, a keyed digest its worker needs. A later erasure removes emptied rows, except those of point 4, and normal
   pruning removes all of them.
4. **Work that waits outside the Jobs database.** Unfinished embeddings pipeline jobs and archive uploads also keep an
   emptied, cancelled row, even when they were only queued. Their work waits in a Redis message or a stored upload, and
   that row is the only proof that it was cancelled. A Redis stage now checks its job first and drops the message when
   that job is cancelled. An upload with such a row is marked cancelled, so that normal retention removes its file. A
   missing row stops nothing, because it can also mean that a worker uses another Jobs database.
5. **One transaction.** Rows change together or not at all, so an interrupted erasure can be run again. On PostgreSQL
   the erasure checks that the row-security scope is set, and fails otherwise. Hidden rows would look like a finished
   erasure. The reading-import and embedding folders are removed after the commit. If only that fails, the next
   attempt finishes it but reports no jobs, so the server log keeps the number.
6. **Named tables.** The tables are listed in code, because a PostgreSQL Jobs database can share its schema with content
   stores that also have an owner column. A test fails when the Jobs database has a table that is neither erased nor
   named as not personal. The two workspace vector tables of PR 5993 are already listed.
7. **Jobs without an owner** belong to the account of a single-user server and are erased with it, except admin
   webhooks. On a multi-user server they stay.
8. **Embeddings messages in Redis.** A worker deletes a message once it is handled. When a worker starts, it also
   deletes the handled messages that earlier versions left behind. After the jobs, an erasure deletes the user's
   messages from the live and the dead-letter streams, with their checkpoints, operator notes and requeue keys. That
   includes the dead-letter names of versions before 2026-12-12. It takes each message away from the worker that holds
   it, so that worker cannot pass the text on. Operators can no longer retry the user's failed messages. A retry would
   be refused anyway, because the job is cancelled. Failed messages of other users stay. Messages without an owner
   follow point 7.
9. **The Jobs audit trail.** The user's job entries in `jobs_audit.db` are deleted, also when `JOBS_AUDIT_ENABLED` is
   off by now, and so are those that wait in `audit_fallback_queue.jsonl` beside it. If point 8 or 9 fails, the
   category fails, and the next attempt repeats it. The reported count is still the number of jobs.
10. **Redis is optional.** When nobody set up a Redis and the local default address refuses the connection, the erasure
    skips the streams. When one is set up (an address, port or password in the environment or `config.txt`, or
    `REDIS_ENABLED`), or something else goes wrong, the erasure fails, because the text may still be there.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Blank finished jobs and keep the rows | Keeps a record of what the user did and when, for statistics only. |
| Delete running jobs too | The media worker would not notice and would save the content after the erasure. |
| Wait for running jobs to finish | A job can run for hours or hang, and it would keep adding content. |
| Find tables by their owner column | Could delete from another store in a shared PostgreSQL schema. |
| Stop queued embeddings work when its job is missing | The shipped multi-user Docker setup gives embeddings workers another Jobs database, so all their work would be lost. |
| Keep failed embeddings messages for a retry | Redis cannot blank a message, so the text would stay for as long as the stream does. |
| Limit the length or age of the streams | Would also drop waiting work, and handled text would stay until the limit is reached. |
| Leave jobs as a choice the admin must tick | An admin could erase media and leave its titles and URLs readable. |

## Consequences

- Erasing only chats also cancels the user's running media jobs.
- Requests recorded before this change that would leave job copies behind are refused with a message to record a new
  one.
- Cancelling an embeddings job that runs from Redis now stops its remaining stages. Before, it did not.
- Features that show a job's progress can keep showing an erased job as waiting or failed.
- A worker in the middle of a step can still save the output of that step. Running the erasure again removes it.
- Embeddings workers must use the Jobs database of the API. Otherwise a worker cannot see that a job was cancelled and
  logs a warning for each message. An erasure still deletes the messages that are in Redis.
  `Dockerfiles/docker-compose.embeddings.yml` does not set this up.
- The length and age of a live stream now describe waiting work. Before, handled messages counted too, also for the
  limits that refuse new embeddings requests.
- A Redis account with restricted rights needs `XDEL`, `XINFO` and `XRANGE` for the workers. Without them the work still
  runs, a warning is logged and the text stays. The API's account needs `SCAN`, `GET`, `DEL`, `XRANGE`, `XACK`, `XDEL`,
  `MULTI` and `EXEC`, or erasures fail.
- After an upgrade from a version without enqueue receipts, a repeated request can run the first stage again, because
  the message that proved it had run is gone. This ends with `EMBEDDINGS_REDIS_IDEMPOTENCY_TTL`, by default one day.
- Not covered: jobs created while the erasure runs, a worker that kept running after its job was given to another
  worker, Slack and Discord jobs recorded under an outside user id, attachments whose job was pruned earlier, an audit
  entry that a process has not written yet, audit entries about a renewed lease on a multi-user server (a job number
  and a time, without an owner, until the audit trail's own clean-up removes them, which needs auditing to be on),
  dead letters of a multi-user server that name no owner, temporary files of the audio pipeline and unfinished
  audiobook output, which their jobs already leave behind, copies in domain stores without an erasure category, and
  backups, including Redis's own files until it rewrites them.

## Follow-up

- Give the workers in `docker-compose.embeddings.yml` the Jobs database of the API.
- Remove the audio pipeline's downloaded and converted files when its jobs end.
