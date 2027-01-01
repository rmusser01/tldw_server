---
id: TASK-13922
title: Workflow run cancelled through the API ends failed/invariant_violation when
  its step then fails
status: Done
labels:
- workflows
- backend
- bug
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
WorkflowEngine.cancel() (engine.py, behind POST /api/v1/workflows/runs/{id}/control with action cancel) sets the run to cancelled and cancel_requested, and kills recorded subprocess groups, but cancels no asyncio task. If the step in flight then raises (for example a RuntimeError from its killed subprocess), the step loop's failure path calls _update_run_status_guarded(status='failed') from cancelled. That transition is not allowed, and its default on_reject='fail_run' overwrites the run with status failed and error invariant_violation. Events: run_cancelled, step_failed, transition_rejected, run_failed. Measured on origin/dev e06eeec68c and with TASK-13891's fix (reviewer probe rv_fu2wf_probe_cancel_api.py). TASK-13891 keeps 'cancelled' for a step's own CancelledError after an API cancel, as dev did, and leaves this case as it was.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A run cancelled through the API stays cancelled, with no run_failed event, when its in-flight step then raises any exception, in start_run and continue_run, with a test
- [x] #2 A run that was not cancelled still fails as before when a step raises
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed on dev by TASK-15851 (_update_run_status_guarded: a cancelled run never moves, engine.py:465). Probe at origin/dev 30ac859c9d: cancel then RuntimeError ends cancelled/cancelled_by_user in start_run and continue_run, with retry 0 and 2. Added test_user_cancel_then_a_raising_step_ends_cancelled (tests/Workflows/test_engine_idempotent_lifecycle.py, 4 cases). RED with that guard disabled in place: the two retry-0 cases fail with ('failed', 'invariant_violation'); GREEN on dev: 4 passed. AC 2 is covered by test_engine_state_contracts.py (a raising step fails the run) and test_engine_step_own_cancelled_error.py::test_a_step_that_raises_its_own_cancelled_error_fails_the_run (both entry points). Test-only change: no docs or Bandit-relevant code.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A run cancelled through the API already stays cancelled on dev when its in-flight step then raises (TASK-15851). This adds the regression test the task asked for, over start_run and continue_run with and without retries.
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
