---
id: TASK-17800
title: Return Prompt Studio readers left open by ended threads
status: Done
labels:
- backend
- prompt-studio
- postgresql
dependencies:
- TASK-15721.3442
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-15721.3442, PromptStudioDatabase keeps every thread's PostgreSQL reader in a dictionary. A thread that ends without closing its reader leaves it there with its read transaction open until the whole database object is idle. That transaction blocks statements that need an exclusive table lock. On dev the prompt_studio suite hangs on PostgreSQL from its first file: the next test's TRUNCATE waits for readers of a finished ThreadPoolExecutor. Only tests are known to do this. The server's requests read on the event loop thread or on shared worker threads that keep running, and a live server on dev showed no reader left by an ended thread.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 close_connection returns the calling thread's reader and the readers of ended threads, and keeps readers of live threads
- [x] #2 A finished request returns the readers of ended threads while another thread's lease is still active
- [x] #3 The prompt_studio suite no longer hangs on PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. ADR-020, ADR-021 and ADR-055 already govern reader ownership; this only widens which idle readers a close returns.

close_connection and the per-request teardown share detach_readers(thread). It now also returns readers whose owning thread has ended.

Verification on PostgreSQL 18, without the fix: the two new unit tests fail (8 others pass), and the suite hangs from its first file, with pg_stat_activity showing 'idle in transaction' readers blocking TRUNCATE. With the fix: 10 of 10 unit tests pass. The 141 suite files, run in four groups with a 600 s limit per test, finish with 2,053 passed, 17 skipped and 3 failed. No test timed out.

The 3 failures are identical on dev and come from the local PostgreSQL using a Pacific session time zone: test_entity_job_history_and_cancel.py (1) and test_jobs_lease_interval_binding.py (2) compare columns stored without a time zone with ones that have it. The 32 PostgreSQL cases in those two files pass with PGTZ=UTC.

Running app: a server from dev without the fix, on PostgreSQL, was sent ordinary requests, 80 parallel requests and an open event stream. No ended thread left a transaction open; the result was the same with the fix. An open event stream keeps one read transaction open until the stream ends, with or without this change; that is not addressed here.

Known limit: a finished request returns nothing while its own thread still holds another lease on the same database, or when a different thread ends the lease beside active ones. On the server, overlapping requests share the event loop thread, so ended threads' readers would then wait for the last lease. This is accepted: no server route was found where a reading thread ends.

Ruff and Bandit are clean on the touched code. No documentation needed changing.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Closing a Prompt Studio database connection now also returns PostgreSQL readers left by threads that have ended, so their open transactions no longer block TRUNCATE and the prompt_studio suite finishes. Two regression tests cover direct closes and finished requests beside a lease held by another thread.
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
