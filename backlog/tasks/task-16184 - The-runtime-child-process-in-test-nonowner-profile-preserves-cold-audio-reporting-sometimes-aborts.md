---
id: TASK-16184
title: The runtime child process in test_nonowner_profile_preserves_cold_audio_reporting
  sometimes aborts
status: To Do
labels:
- authnz
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
tests/AuthNZ/integration/test_postgres_runtime_schema.py::test_nonowner_profile_preserves_cold_audio_reporting fails intermittently with 'Runtime subprocess failed (diagnostics withheld)', assert -6 == 0: the python -c child that _run_runtime (test_database_runtime_selection.py) starts is killed by SIGABRT. Seen on macOS with the local Docker Postgres on 2026-12-09: once in three combined AuthNZ passes; alone, 2 failures in 6 runs on feat/authnz-test-leaks-15687 and 1 in 10 at 6cea8ee366, on both parameters. The child gets an explicit env, so the parent process's state does not cause it. The cause is unknown because _run_runtime withholds the child's output (it can contain DSNs); the child runs asyncio.run with a Postgres pool and the audit services, so an abort at interpreter shutdown is a guess, not verified. Found by the TASK-15687 runs.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 _run_runtime reports a failed child's exit signal and a redacted tail of its stderr (DSNs and secrets removed), with a test that the redaction removes a DSN
- [ ] #2 The abort's cause is found and fixed, and the test passes 20 runs in a row alone on macOS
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
