---
id: TASK-13920
title: media_ingest and the orphan reaper block the event loop for terminate_process's
  grace
status: Done
labels:
- workflows
- backend
- performance
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
terminate_process (Workflows/subprocess_utils.py) sends SIGTERM, then time.sleep()s its 5 s grace before SIGKILL. Three callers run it on the event loop and stall every request for 5 s: media_ingest's cooperative-cancel branch and its timeout branch (Workflows/adapters/media/ingest.py, the two plain terminate_process(task) calls in the poll; the CancelledError branch already uses asyncio.to_thread), and WorkflowEngine._reap_orphans (engine.py, terminate_process(task, grace_ms=grace_ms)), which every SYNC start_run awaits before its first step. engine.cancel() also calls it synchronously for each recorded subprocess. Found while planning TASK-13887.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 media_ingest's cooperative-cancel and timeout branches terminate the download off the event loop, with a test that the loop keeps running during the grace
- [x] #2 The orphan reaper and engine.cancel() terminate a step's subprocess off the event loop, with a test
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Also (clean review of #3308, Minor 4; pre-existing, the same call as on dev): if context['is_cancelled']() raises during a media_ingest download (Workflows/adapters/media/ingest.py, the loop-top check in the poll; the engine's callback is lambda: self.db.is_cancel_requested(run_id), so e.g. sqlite3.OperationalError('database is locked')), the exception leaves the poll with yt-dlp still running, and nothing terminates it. The reviewer's suggested fix: wrap the poll in try/except BaseException that runs await asyncio.to_thread(terminate_process, task) and re-raises, which also subsumes today's CancelledError branch and moves that termination off the event loop, as this task asks.
2026-12-17 (Workflows backlog burn-down): every event-loop caller of terminate_process now runs it via asyncio.to_thread: media_ingest's cooperative cancel, timeout and (new) any exception from the poll, e.g. is_cancelled() raising sqlite3.OperationalError, which used to leave yt-dlp running; the orphan reaper; and the async callers of the sync WorkflowEngine.cancel() (control_run's cancel route, VoiceAssistant cancel_workflow, the engine's blocked-owner pause in _wait_if_paused). The take-back sweep already called cancel() from a thread. The reaper claims its stale rows before its first await (so another run's pass on the same loop cannot requeue the same orphan), terminates them side by side, and, if cancelled meanwhile, still writes the events and requeues before re-raising. Tests (each fails on origin/dev c5fb7b34b6, passes with the fix): three in adapters/test_control_fanout_cancellation.py (terminate runs off the loop thread for cancel and timeout; a raising cancel check terminates), test_control_run_cancel_terminates_the_subprocess_off_the_event_loop (test_engine_idempotent_lifecycle.py), and in test_orphan_requeue_unit.py test_two_reaper_passes_on_one_loop_requeue_an_orphan_once (also fails with the claim moved after the gather) and test_a_reaper_pass_cancelled_during_the_grace_still_requeues_the_orphan. 'The loop keeps running' is shown by terminate running off the loop thread. Broad run: 2531 passed, 6 skipped (stress tests off by default), 1 failed: test_workflows_db_websocket_load.py's real-network benchmark, whose server did not start within 60 s at load average 48; it fails the same way on origin/dev c5fb7b34b6 at that load. Docs: CHANGELOG [Unreleased]/Fixed. Bandit and mypy are not installed in the local venv and were not run. Known limits: terminate_process still sleeps its full grace, now in a worker thread (one per orphan in a reaper pass); the cancel request still waits for it before answering; open PR #5309 adds sync engine.cancel() calls in orchestration that will need the same treatment.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Ending a workflow step's subprocess no longer blocks the event loop for its 5 s grace: media_ingest, the orphan reaper and every async caller of engine.cancel() run terminate_process in a worker thread. The reaper claims its rows first, so two passes on one loop cannot requeue an orphan twice, and a cancelled pass still requeues.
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
