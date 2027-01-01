---
id: TASK-16134
title: A take-back fails the account's open meetings dispatches again, processing
  ones included
status: Done
labels:
- authnz
- security
- meetings
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Regression from #3856 (TASK-15721.1214, commit aac8fe4891): MeetingsDatabase.update_integration_dispatch became the worker's lease-settle (it updates only a processing row with a live lease), so the take-back sweep's per-row calls on queued and retrying dispatches matched nothing and failed none. With MEETINGS_WEBHOOK_DLQ_ENABLED on, an intruder's queued or retrying meetings webhook was delivered after the unlock. #3856 also made the worker re-claim a processing row whose lease lapsed or is NULL, which the sweep left by the 2026-11-28 decision. Three tests in tests/AuthNZ_SQLite/test_take_back_sweep_sqlite.py failed on dev; PRs to dev run no tests (ADR-106).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A take-back fails every queued, retrying and processing meetings dispatch of the account, and none of them can be claimed afterwards
- [x] #2 A worker's late settle of a dispatch the take-back failed changes nothing, and another owner's dispatches are untouched
- [x] #3 ADR 104 records that processing dispatches are failed too, and why
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Cause (investigation 2026-12-07): since aac8fe4891 update_integration_dispatch updates only WHERE status = 'processing' AND attempts = ? AND next_attempt_at > now; the sweep listed queued and retrying rows and called it per row, so every call matched 0 rows. A scratch run with only that method reverted made the three failing tests pass.
Fix: MeetingsDatabase.fail_unfinished_integration_dispatches(*, last_error, user_id) sets the user's queued, retrying and processing rows to failed in one UPDATE (next_attempt_at NULL, last_error account_taken_back); _fail_meetings_dispatches opens the store, checks stop, calls it once and closes in finally. A worker's late settle then matches nothing (it needs status processing).
Decision (revises the 2026-11-28 owner decision that left processing rows): its reason, 'the lock held them, and the unlock would send them', now covers them: a lapsed or NULL lease is re-claimed after the unlock, and a live lease whose send fails briefly is set to retrying and sent after it. Cost: a dispatch a worker is sending at that moment is marked failed although it may arrive (ADR 104 known limit).
Tests: test_take_back_sweep_sqlite.py (:507 counts 7, the processing row expected failed, claim_due_integration_dispatches == [] after the sweep; the stop test holds a queued dispatch that stays queued); tests/Meetings/test_meetings_db.py::test_fail_unfinished_dispatches_beats_a_late_settle (two owners, late settle returns False). Mutations: dropping processing from the UPDATE and dropping the stop check each fail a test.
Follow-up, not fixed (pre-existing): the meetings step runs after the workflows retry scan inside the same 20 s step limit; if the workflows store stalls, stop is set and the meetings step fails nothing; the owner's notice says webhook retries were not checked.
Definition of Done: Bandit is not installed locally; ruff's S rules report nothing new on Meetings_DB.py and take_back_sweep.py, and the security gate runs Bandit. Known skips: none.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A take-back again fails every open meetings integration dispatch of the account (queued, retrying and processing), so an intruder's webhook is not sent after the unlock. Regression from #3856 (TASK-15721.1214); ADR 104, the Meetings developer guide and the CHANGELOG take-back entry updated.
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
