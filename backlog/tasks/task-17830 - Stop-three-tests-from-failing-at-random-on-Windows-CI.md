---
id: TASK-17830
title: Stop three tests from failing at random on Windows CI
status: Done
labels:
- tests
- ci
- windows
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The 0.1.48 release run on Windows failed three tests at random. test_async_routing_does_not_open_creating_media_db failed because the shared claims rebuild worker, left running by an earlier test, saved its five-second health row into the directory the test expects to stay absent. test_failed_attempt_still_paces_the_next_start failed because Windows clocks advance in 15.6 ms steps, so a 0.15 s wait read as 0.13999 s against a 0.14 s floor. test_auto_commit_decodes_exact_boundary_and_retains_later_audio timed out because its first decode loads the whole app config from disk inside the test's two-second wait, and that load stalled. All three are test-only.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each Claims test stops the shared rebuild worker it started
- [x] #2 The claims routing test passes when the worker saves on every loop after the parse-mode tests
- [x] #3 The arXiv pacing test tolerates coarse clocks and still fails when pacing is removed
- [x] #4 The persona transcriber tests load settings before their timed wait starts
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The release branch keeps the old tests; a failed shard there is rerun. ADR required: no. ADR path: N/A. Reason: test-only isolation and tolerance change.
Verification (macOS, Python 3.12): python -m pytest over tldw_Server_API/tests/Claims in four parts: 1799 passed, 35 skipped. tests/Research/test_arxiv_request_ingestion.py: 11 passed. Parse-mode tests plus the routing test with the worker saving on every loop: 1 failed before, 3 passed after. Same tests with each save slowed to 1.5 s: no worker alive when the next test starts. arXiv test with sleep removed: fails at about 0.0002 s. Bandit (B101 skipped for test asserts): clean.
Known limits: not run on Windows locally; the clock-step cause is read from the CI log. No documentation change is needed.
Persona transcriber: tests/Persona/test_persona_whisper_transcriber.py 28 passed. With each config load slowed to 2.5 s, both Parakeet auto-commit cases time out before the change and all four cases pass after it. Bandit: clean.

Review follow-up: the persona fixture now loads loaded_config_data, the object the decode reads, and tests/Persona/test_persona_parakeet_turn.py does the same before its first timed decode. Both files: 41 passed. With each config load slowed to 2.5 s, the Parakeet cases in both files pass. The Windows CI log shows the config step taking 2.016 s against 7 ms later in the same run; why the runner stalled is not known.
Also covers test_process_creation_is_bounded_by_analyzer_local_timeout, which failed once on Ubuntu 3.12 in the release run. Its 0.2 second outer guard could expire before the adapter's own 0.02 second limit when the runner stalled; a 0.25 second stall reproduces it. The guard only stops a hang, so it is now 5 seconds.
The arXiv pacing test now starts its clock before the first start is recorded. A 100 ms stall right after that point failed the old version and passes now; with pacing removed the test still fails.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A Claims autouse fixture stops the shared rebuild worker after each test, waits for its thread to end, and drops it. The arXiv pacing floor is 0.1 s for a 0.15 s interval, which allows for coarse clocks and still catches missing pacing. The persona Parakeet tests load the app config before their timed waits start. A fourth test, the preflight process-creation timeout, failed the same way on Ubuntu; its outer guard is now 5 seconds, so a stalled runner can't beat the adapter's own limit.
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
