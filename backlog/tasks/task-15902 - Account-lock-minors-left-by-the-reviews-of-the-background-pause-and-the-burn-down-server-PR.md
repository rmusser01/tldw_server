---
id: TASK-15902
title: 'Account lock: minors left by the reviews of the background pause and the burn-down
  server PR'
status: In Progress
labels:
- authnz
dependencies:
- TASK-15852
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Small findings of the reviews of TASK-15851 (the background pause) and of the burn-down server PR (TASK-15680, TASK-15852, TASK-15853) that were not fixed there. None blocks; each is either fixed or recorded as accepted in ADR 104.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each minor listed in the notes is fixed, or ADR 104 Known limits says why it is accepted
- [x] #2 An automated test locks a real user in the AuthNZ store and then claims a job with the real helper
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Filed 2026-11-30. From TASK-15851's reviews (moved here from the notes of TASK-15852): a subprocess recorded between cancel()'s read and its sweep is not terminated by cancel(); no test pins that a cancel that does not apply terminates nothing; the workflows dead-letter loop retries at once, with one warning per row, when its deferral write for a blocked owner keeps failing; the step attempt that detects the block still calls its adapter if cancel() could not write the cancel flag; after an owner-blocked cancel the event log also has cancel_acknowledged with reason cancelled_by_user; record_audio_workflow_skipped does not check the attempt's adapter and occurrence id as record_audio_workflow_terminal does; for a blocked owner whose webhook URL the egress policy rejects, the webhook_delivery blocked event is still written before the owner check; the owner check for a run that ends is read from the process's snapshot, so a run ending within about 30 seconds after the lock can still send its completion webhook.
From the burn-down server PR's reviews: CreateJobCommand runs str() on every owner that is not None, and IdempotentOperationCommand was not given the same rule; the registration fallback of magic-link verify adopts a user who met none of the route's checks; enable_mfa(conn=) asks for the pool inside the caller's transaction; the process MFA singleton is never reset between tests, so tests that turn MFA on turn it off again by hand; one skipped automation run stands for every skip until another run exists; the console reset prints that two-factor authentication was turned off when it was already off; the older twin of the waited assertion in the PostgreSQL identity-write race test cannot fail.
Notes 1, 3 and 13 accepted in ADR 104 (:131, :125 and :225 at a1da454783).
Notes 5 and 8 were already accepted (ADR 104 :235 and :234 at a1da454783).
Notes 9 and 10 fixed in PR E: CreateJobCommand refuses an owner that is not text, an int or absent (697c871bc9); magic-link registration no longer adopts an account it did not create (19d8630ce5). AC #2: test_a_locked_owners_queued_job_is_claimed_only_after_the_unlock (SQLite and PostgreSQL), with a mutation check.
Notes 11, 12, 14 and 15 stay open for PR E2, after PR B merges.
Notes 2, 4, 6 and 7 are Part 2 (PR F), with the finding that _WF_NONCRITICAL_EXCEPTIONS (engine.py:29-40) has no sqlite3.Error or backend DatabaseError, so a real failure of the cancel-flag write propagates out of cancel() after the status write.
ADR required: no (ADR 104 amended in place).
IdempotentOperationCommand needed no change for note 9: it takes its owner from the already-normalised CreateJobCommand and already requires non-empty text (tldw_Server_API/app/core/Utils/jobs_operation_contracts.py:1302-1304).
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
