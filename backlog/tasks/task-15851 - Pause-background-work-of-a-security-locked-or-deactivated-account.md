---
id: TASK-15851
title: Pause background work of a security-locked or deactivated account
status: Done
labels:
- authnz
- security
dependencies:
- TASK-15679
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR 4a of the session feature (design section 4): queued, scheduled and retried background work of a locked or deactivated account waits or is skipped, and resumes on unlock.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Workflow, watchlist and ACP schedules, scheduled-task automations, companion reflections and claims review metrics skip a blocked owner's fires and do not catch up
- [x] #2 Core Scheduler tasks of a blocked owner complete as skipped and close the records waiting on them; workflow and meetings webhook retries of a blocked owner wait without spending an attempt
- [x] #3 A running workflow of a blocked owner is cancelled with reason owner_blocked and starts no further step (ADR 104)
- [x] #4 A failed lookup of blocked owners never stops other owners' work, never raises into a claim and is logged; the API's event loop never waits on it
- [x] #5 ADR 104 records the pause and what it does not reach
- [x] #6 Jobs of a locked or deactivated owner are not claimed and keep their retry count; after the unlock or reactivation the pause lifts in each process within 30 seconds plus one read, and the job is claimed at the worker's next poll; tests on SQLite and PostgreSQL
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Renumbered from TASK-15701 on 2026-11-29: dev took that id meanwhile (the task 'Clarify password reset and sign-in emails') while this branch was not yet pushed. The plan, ADR 104, the design, the CHANGELOG and the code comments were updated with it.
2026-11-29: the first criterion was reworded after the records review of the finished branch. It said 'claimed within 30 seconds of the unlock', but the 30 seconds bound only when each process lifts the pause; a worker that has polled an empty queue backs off up to 30 seconds more. The reworded criterion is now the last in the list.
2026-11-29, verification on the final head 27613c41fd (macOS, SQLite and a local PostgreSQL container, one pytest process at a time; a pull request to dev runs only static checks since ADR-106, so these runs are the test evidence): tests/Workflows, tests/Watchlists and the function-size ratchet 2767 passed, 11 skipped, 1 xpassed; tests/AuthNZ_SQLite 737 passed; the PostgreSQL lock, session-cap and auth files with TLDW_TEST_POSTGRES_REQUIRED=1 175 passed, 0 skipped; tests/Jobs 2546 passed, 1592 skipped, and with PostgreSQL and RUN_JOBS=1 4133 passed, 5 skipped; 124 other test files that touch the changed code 4117 passed, 12 skipped, 7 failed (the same 7 fail on dev at 0cb8fe10f7: 6 CI workflow-contract tests that need python and coverage on PATH, and the WebSocket sandbox test of TASK-15687); tests/lint and tests/Docs 753 passed. tests/Agent_Client_Protocol, Notifications, Personalization, Meetings, Claims and Admin ran one commit set earlier (before the two-line completion-webhook and cancel-lookup fix): together with Workflows and Watchlists 7282 passed, 43 skipped, 35 failed and 6 errors, all failing the same way on dev except one order-dependent claims test that passes alone on both trees. Gates: test-quality triage, OpenAPI fingerprint, shard coverage, Backlog ids, git diff --check, ruff against the base (no new finding). Live check on a running multi-user server before the fix round: every point passed (the PR body has the table). Claim timing with 1,000 blocked owners' jobs ahead and 10,000 blocked ids: SQLite median 8.3 ms, PostgreSQL median 83.8 ms.
Bandit is not installed locally and was not run. Known limits are in ADR 104 (Known limits; Background work (PR 4a)); what the pause does not reach is TASK-15852; the Jobs int-owner defect found on the way is TASK-15853; the take-back sweep is TASK-15683.
Renumbered a second time on 2026-11-29, from TASK-15771: open pull requests took TASK-15771 to TASK-15773 while this branch was still local. The ids named in the notes above are the current ones.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
In multi-user mode the background work of a security-locked or deactivated account is paused. One per-process, cached, fail-open read of the blocked owners (core/AuthNZ/blocked_owners.py) serves every caller and never runs on an event loop. The Jobs claim skips their queued jobs on SQLite and PostgreSQL and keeps the retry count (the administrator domains admin_backups, maintenance, byok and privilege_maps are exempt, owner decision); workflow, watchlist and ACP schedules, scheduled-task automations, companion reflections and claims review metrics skip their fires without catching up; core Scheduler handlers complete their tasks as skipped and close the records that wait on them; workflow and meetings webhook retries wait without spending an attempt; a running workflow is cancelled with reason owner_blocked, starts no further step, and no completion webhook goes out for a run that is cancelled or ends while its owner is blocked. After an unlock or reactivation the pause lifts in each process within 30 seconds plus one read. No migration, no new setting, no route or schema change. The WebUI's lock confirmation line says what now happens. Records: ADR 104, the design doc, the CHANGELOG, the plan's closing sections.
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
