---
id: TASK-18263
title: Let Watchlist audio briefings use a submit-only Scheduler
status: Done
labels:
- watchlists
- scheduler
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audio briefings report queue_unavailable when the Scheduler has no local worker pool, because _ensure_workflows_queue_has_worker calls scale_workers, which raises without a pool. Collection and text delivery accept that setup through the shared ensure_schedule_queue_worker helper. No app code starts a submit-only Scheduler today, so nothing fails yet. Found in the review of the 2026-12-26 dev merge into PR 5965.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Audio briefings are queued when worker_pool is None
- [x] #2 A full local pool still reports queue_unavailable
- [x] #3 A test covers both cases
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Audio follows the rule the shared helper already has.
trigger_audio_briefing now calls ensure_schedule_queue_worker, and its own copy of the check is gone. A full pool still reports workflows_queue_has_no_workers. Other errors while adding a worker still report workflows_queue_scale_failed.
Review fixes: a stopped Scheduler again reports workflows_queue_scale_failed, because the shared helper now raises WorkerOverloadError only for a full pool and SchedulerError when stopped. Both cases are logged. The helper's docstring lists the queues an external worker must serve. The new test checks the stored task instead of a mocked submit.
Found in the live check: unset audio settings reached the workflow as the text "None", so the script opened with "This is None." They are now sent as empty text.
An unset AI provider or model reaches the provider call as null, so the configured default model applies.
A separate persona provider without its own model uses its own default, not the main model, in stored jobs and in the outputs endpoint.
Three Scheduler security tests had failed on dev since 2026-12-18 (1702f9c8f6b) because they set no backend. They reach the payload and name checks again.
The engine still renders null as "None" for other workflows: TASK-18275.
TASK-18274, the payload filter that rejected ordinary article text, was then approved and fixed in the same PR.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Audio briefings are queued when the Scheduler has no local worker pool, so a separate worker process can run them.
Verification: a test with a real Scheduler started without workers failed before the fix and passes now. The audio, delivery, fulfillment, operator recovery and output enrichment suites pass (123). Live check: one process submitted, a second process with workers ran the workflow and wrote the MP3 with local speech and no provider key. A full pool and a stopped Scheduler both reported queue_unavailable.
Lands in PR 5965 with the other Radar follow-ups.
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
