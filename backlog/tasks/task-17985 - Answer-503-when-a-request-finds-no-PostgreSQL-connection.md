---
id: TASK-17985
title: Answer 503 when a request finds no PostgreSQL connection
status: Done
labels:
- database
- postgresql
- api
dependencies:
- TASK-17920
updated_date: 2026-12-26 07:20
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-17920 every failed PostgreSQL checkout raises ConnectionUnavailableError. Feed create and update answer 503 database_unavailable, but the workflow and ACP schedule endpoints let it become a generic 500. One app-level exception handler should cover every endpoint that does not catch the error itself. Stacked on PR 6031.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workflow and ACP schedule requests answer 503 with detail database_unavailable when no connection is available
- [x] #2 One app-level handler does this, also for the Media DB error subclass, and other database errors still answer 500
- [x] #3 The feed create and update handlers only re-raise, and their response is unchanged
- [x] #4 No response contains driver text
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This adds one exception handler beside the existing ones and one branch to the existing database-error mapper; no contract, schema or dependency decision changes.

The handler alone was not enough. map_db_error_to_http, used by most database dependencies and endpoints, turned the outage into 500 before the handler could see it, so it now answers 503 too and the handler reuses it. The mapper follows __cause__, because ChaChaNotes and Prompt Studio raise their own error from the failed checkout.

Review found two more schedule problems, both fixed: an admin rescan answered 200 in an outage, and a schedule saved just before the connection was lost answered an error, which invites a retry that saves a second one.

Accepted: a background rescan that fails now retries at the next heartbeat (at most 5 s) instead of after 30 s, and skips research-wait recovery for that round. An ACP create can wait for the pool twice after saving.

Known limits: endpoints that catch the database error and answer 500 themselves without the mapper still do, for example in reading, outputs, audiobooks, evaluations and some watchlists routes. An outage hidden in an error type that http_errors.py does not list still answers 500.

Stacked on PR 6031 (TASK-17920).
Renumbered from TASK-17921, which PR 6038 also used.
Verification: each behaviour test failed before its change (15, then 6 after the review). At 9554ab9eed0, 787 focused tests passed and 4 failed; the 4, in test_acp_schedules.py, also failed on the base commit. The CI lint suite, commit hooks, Bandit and the ruff and mypy ratchets report nothing new. Not run: run_local_ci.py and the full test suite.
Live check on 9554ab9eed0 found a gap: PostgreSQL can drop a pooled connection while it is idle. Its next use failed as a plain DatabaseError, so the schedule list answered 200 [], a lookup 404, and a create that had been saved 500. The pool now discards such a connection at checkout and takes another one, limited by the pool size and the checkout timeout; only when none can be had does it raise ConnectionUnavailableError.
Verification of that fix (277d3a41f5f): its tests failed first. 522 affected tests pass and 6 fail; the 6, in test_media_clone_snapshot_repository.py, also fail on 2640be13e75, before PR 6031. They come from the test server's Los Angeles time zone: all 84 tests in that file pass with PostgreSQL on UTC, and PR 5999 (TASK-17866) fixes the bug. The CI lint suite passes. The live check passes: 503 with connections refused and with PostgreSQL stopped, recovery without a restart, creates whose read-back finds no connection, and a pass on SQLite.
Left for TASK-18031 (on PR 6061): the two accepted points above, the cached Media DB, ChaChaNotes and Prompt Studio connections, which can fail one request after an idle drop.
Known limit: if the connection is lost during the commit itself, the outcome is unknown and a create still answers 500, although the schedule may have been saved.
Added after the PR was first queued: the new outage test file was in no full-suite shard, and test_configured_store_outages.py still expected 500 in an outage. Both are fixed. That test still fails at its last request (GET /watchlists/sources), as on 2640be13e75, until PR 5969 lands, so its final check for stray SQLite files does not run until then. Both edits are the same as in PR 6061.
Merged dev e79e0483bd1 (aeea31f9507): dev now sets the session scope once, without rolling back and trying again, so a dropped connection is recognised by its closed state alone. With 400 pooled connections dropped while idle, all 400 checkouts recovered.
The live check on the merged code failed: ordinary requests waited 5 s and answered 503. The test server's pool held 4 connections (the shipped default is 20) and the notes graph worker kept three of them, one for each thread it had run on. That worker is unchanged from dev; it is a separate problem. The same run showed a real gap here: creating a chat dictionary answered 500, because the dictionary service opens its tables before the endpoint's error handling and raises the ChaChaNotes error. The app-level handler now also receives the store error types and passes on those without a failed checkout behind them.
A repeated live check (20 connections) passed for outages and recovery, and found one more gap: a connection that died during the read-back query itself, not at checkout, still answered 500 for a saved schedule. The create now reports the schedule as saved after any failed read-back; a rescan registers it.
Verification of the final code: 1494 focused tests pass and 2 fail; the 2, in test_configured_store_outages.py, are the ones that wait for PR 5969, and all 12 tests in that file pass with its fix applied. The four test_acp_schedules.py failures above are gone since the dev merge. The CI lint suite (117) passes. In the live check both kinds of schedule answer 201 and are saved once when the read-back fails, and a rescan registers them. In a long outage with many waiting requests, a feed create answered 422 (could not retrieve the feed); on its own it answers 503.
Left for TASK-18031: get() treats a connection that dies during its query as "no schedule", so a lookup can answer 404, and it then repeats the query for each user directory; list() answers an empty list. An update that saved can answer an error too, but repeating it is harmless.
Known limit: creating a Prompt Studio optimization saves twice, so an outage between the two answers 503 (500 before) and leaves a pending row without a job.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A request that finds no PostgreSQL connection answers 503 database_unavailable, through one app-level handler and the shared database-error mapper. Admin rescans no longer report success in an outage, and a schedule saved just before the connection is lost is reported as created. A pooled connection that PostgreSQL dropped while idle is replaced at checkout, so it no longer reads as an empty list, a 404 or a failed create.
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
