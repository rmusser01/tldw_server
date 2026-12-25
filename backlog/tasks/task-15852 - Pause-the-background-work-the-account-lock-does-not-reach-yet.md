---
id: TASK-15852
title: Pause the background work the account lock does not reach yet
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15851
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15851 pauses Jobs claims, scheduled fires, core Scheduler tasks, webhook retries and workflow runs of a locked or deactivated account. Not paused: the embeddings workers on Redis Streams (core/Embeddings/services/redis_worker.py _worker_loop); detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion); claims-alert emails (services/claims_alerts_scheduler.py run_claims_alerts_once); WebSub renewal (core/Watchlists/websub.py renew_expiring_subscriptions); jobs already executing (no cooperative pause).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each listed producer skips a locked or deactivated owner, or ADR 104 records why it does not
- [x] #2 Claims-alert emails and WebSub renewal are not sent for a blocked owner, proven by tests
- [x] #3 After an audio-briefing task was skipped for a blocked owner, the run-audio endpoint shows failed with the reason, not completed with no audio (api/v1/endpoints/watchlists.py get_run_audio)
- [x] #4 blocked_owners: every refresh runs in the background thread, callers off the event loop only wait for it, and a read that hangs is replaced at most once per 30 seconds (today a new read starts about every 5 seconds while reads hang, and waiting callers hold default-executor threads)
- [x] #5 A skipped scheduled-task automation fire of a blocked owner leaves a record the owner can see (today only a debug log line; a one-shot automation due during the lock is lost without a trace)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15702 on 2026-11-29 together with TASK-15851 (was TASK-15701): the old id was below the highest id of the open pull requests and not yet on dev, so another branch could have taken it.
2026-11-29, minors of the scoped re-review of TASK-15851's final fix round, not fixed there: (1) WorkflowEngine.cancel reads the run's recorded subprocesses before its status write, guarded only by the engine's non-critical exception tuple, so a database error in that read aborts the cancel before it is applied; the next attempt or the orphan reaper cancels again. (2) A subprocess recorded between that read and the sweep is not terminated by cancel(); the adapter that started it polls for the cancel and kills it itself while the engine lives. (3) No test pins that a cancel that does not apply terminates nothing.
2026-11-29: of the re-review minors above, (1) was fixed before the pull request (cancel()'s subprocess lookup now catches any error and goes on).
2026-11-29, minors of the review before the push of TASK-15851, not fixed there: (a) the workflows dead-letter loop retries at once, with one warning per row, when its deferral write for a blocked owner keeps failing (wait one interval when a whole batch was failed deferrals); (b) the step attempt that detects the block still calls its adapter if cancel() could not write the cancel flag (a recorded limit in ADR 104); (c) after an owner-blocked cancel the event log also has cancel_acknowledged with reason cancelled_by_user and run_cancelled by user (pass the stored status_reason through); (d) record_audio_workflow_skipped does not check the attempt's adapter and occurrence id as record_audio_workflow_terminal does; (e) until criterion 4 is built, socket-level timeouts (keepalives, tcp_user_timeout) on the blocked-owner read would bound a read that hangs after connecting; (f) no automated test locks a real user in the AuthNZ store and then claims with the real helper (the live check did); (g) for a blocked owner whose webhook URL the egress policy rejects, the webhook_delivery blocked event is still written before the owner check; (h) the owner check for a run that ends is read from the process's snapshot, so a run ending within about 30 seconds after the lock can still send its completion webhook.
Renumbered a second time on 2026-11-29, from TASK-15772: open pull requests took TASK-15771 to TASK-15773 while this branch was still local. The ids named in the notes above are the current ones.
2026-11-30: built by the burn-down server PR. The minors of TASK-15851's reviews listed above that are still open moved to TASK-15902; (e) is settled by criterion 4 (no read runs on a caller's thread).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Criteria 1 and 2: a WebSub hub's push for a blocked owner is answered 503 with Retry-After after its token and signature checks and nothing is stored (the owner checked is the subscription's); WebSub renewal and claims-alert evaluation and email skip a blocked owner on both backends; ADR 104 records why the embeddings stream workers and the evaluation, research, sandbox and persona tasks are left. Criterion 3: a skipped audio briefing is mirrored onto its run as failed with fallback_reason owner_blocked, which the run-audio endpoint answers. Criterion 4: every blocked-owner read runs in the refresh thread; an off-loop caller waits for what is left of the deadline and once more for a second read when the first was invalidated; a hung read is replaced once per 30 seconds. Criterion 5: a skipped automation leaves one run of status skipped for each stretch of skips.
Tests: Local runs (CI on a pull request to dev runs no test suite). On the pushed code: the two account-lock SQLite files 99 passed; the PostgreSQL lock module 68 passed; the PostgreSQL set of 8 files 98 passed, with 1 fixture error in the setup of the session's first test (TASK-15684); tests/lint and tests/Docs 804 passed; Watchlists, Collections, Claims, Notifications, Workflows, Utils and Services 7915 passed and 43 skipped, with 2 failures and 4 teardown errors in tests this change does not touch, which pass when their files run alone. On the head before the last rebase (it brought 8 lines of application code from dev) and the last commit (tests and records only): tests/AuthNZ_SQLite 802 passed and 1 stale test failed, since fixed; tests/Jobs 2554 passed on SQLite and 4146 on PostgreSQL with RUN_JOBS=1; 9 more test files that name the changed code 337 passed; AuthNZ unit and Admin 4931 passed, and the failures there were dev's own (34 fixed on dev since, 6 fail the same way on plain dev); frontend 7394 passed in the shared UI and 431 in the web app. The pull request lists every run and its comparison with plain dev.
Documentation: ADR 104 (Background work, Known limits), the design document, the CHANGELOG.
Known skips: not checked on a running server (the eleventh wrong code inside a minute answering 429; what a WebSub hub does with a 503; the WebUI link page in a browser). Bandit is not installed locally; ruff's S rules on the touched application files report nothing on a line this change added or changed. Follow-up TASK-15902.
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
