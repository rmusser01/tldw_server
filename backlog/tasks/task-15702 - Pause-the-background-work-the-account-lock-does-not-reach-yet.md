---
id: TASK-15702
title: Pause the background work the account lock does not reach yet
status: To Do
labels:
- authnz
- security
dependencies:
- TASK-15701
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-15701 pauses Jobs claims, scheduled fires, core Scheduler tasks, webhook retries and workflow runs of a locked or deactivated account. Not paused: the embeddings workers on Redis Streams (core/Embeddings/services/redis_worker.py _worker_loop); detached in-process tasks (evaluation runs, research, sandbox, persona, WebSub push ingestion); claims-alert emails (services/claims_alerts_scheduler.py run_claims_alerts_once); WebSub renewal (core/Watchlists/websub.py renew_expiring_subscriptions); jobs already executing (no cooperative pause).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each listed producer skips a locked or deactivated owner, or ADR 104 records why it does not
- [ ] #2 Claims-alert emails and WebSub renewal are not sent for a blocked owner, proven by tests
- [ ] #3 After an audio-briefing task was skipped for a blocked owner, the run-audio endpoint shows failed with the reason, not completed with no audio (api/v1/endpoints/watchlists.py get_run_audio)
- [ ] #4 blocked_owners: every refresh runs in the background thread, callers off the event loop only wait for it, and a read that hangs is replaced at most once per 30 seconds (today a new read starts about every 5 seconds while reads hang, and waiting callers hold default-executor threads)
- [ ] #5 A skipped scheduled-task automation fire of a blocked owner leaves a record the owner can see (today only a debug log line; a one-shot automation due during the lock is lost without a trace)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->
