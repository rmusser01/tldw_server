---
id: TASK-18271
title: Retry Claims jobs that failed because no PostgreSQL connection was available
status: Done
labels:
- claims
- jobs
- postgresql
dependencies:
- TASK-17920
- TASK-17985
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Claims analytics export, review metrics and cluster rebuild jobs treat a failed PostgreSQL checkout (ConnectionUnavailableError, TASK-17920) as permanent, so a short outage fails the job for good. Retry them with the existing backoff and attempt limit. Found in the review of PR 6031, and must merge after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A Claims job that fails because no PostgreSQL connection was available is retried with the existing backoff and attempt limit
- [x] #2 Every Claims job type is checked for running again after a partial run, and any that is not safe is made safe or left out with the reason recorded
- [x] #3 An outage during a media claims rebuild leaves the old claims active, and the retry replaces them once
- [x] #4 Any other DatabaseError keeps its current handling, except when recording an alert that was already delivered
- [x] #5 A Claims job survives a PostgreSQL restart that dropped every idle connection (relies on TASK-17985)
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. It extends an existing error classification; no schema, dependency or contract changes.

Stacked on PR 6053 (TASK-17985), which contains PR 6031 (TASK-17920). PR 6031 adds ConnectionUnavailableError, and PR 6053 makes the pool replace connections that a restart dropped. Both must merge first.

Running each job type again after a partial run:
- Media rebuild: safe. Delete and insert share one transaction, so a failed attempt keeps the old claims. It already retried, because the worker retries errors without a retryable flag. The new PostgreSQL test guards this.
- Cluster rebuild: safe. A committed publication is replayed from its receipt.
- Review metrics: safe. One transaction of upserts under an owner lock.
- Analytics export: safe. An artifact left processing with the same job ID is resumed, and ready is final.
- Alert delivery: was not safe. Any database error while recording an accepted webhook failed the job, and the retry sent the alert again. A lost record is now a warning.
- Review notification: a lost receipt left a 15-minute reservation, so earlier retries sent nothing and the job was quarantined. A retry that finds a reservation now waits at least 15 minutes, usually 30 to 40. A message accepted before its receipt was lost can still be sent twice, as Claims_Notifications_Delivery.md states.
After a restart, dead idle connections used to fail one caller each with a plain DatabaseError. PR 6053 fixes that in the pool. This task changes no pool code and only tests that a Claims job survives it.

Known limits: the attempt limit is unchanged, and the Jobs quarantine threshold (two identical failures in a row by default) means an outage that also covers the first retry, about 10 seconds later, still stops the job. A connection lost in the middle of a statement keeps its current handling.

Verification (Python 3.11, private PostgreSQL 18, pytest -p no:randomly):
- Before the fixes: 14 of the 161 Claims tests in the changed files failed, one PostgreSQL worker test failed (review metrics), and the 7 tests for the review findings failed. The restart test fails on the old pool code and passes on PR 6053's.
- After, rebased on PR 6053's pushed head 129153d0d1e: the full Claims, related and pool suites with RUN_JOBS=1 pass (974 + 1244 = 2218 passed, 0 failed, 1 skipped).
- An earlier full run at load 100 to 258 had 11 failures, all missed time limits. Each of those tests passed on rerun and passes in the run above.
- Pre-commit, Ruff and Bandit pass on the rebased commits. The mypy ratchet passed before the rebase, which left the diff unchanged.
- Three Opus reviews: all findings fixed, and the last had none. A later commit only names the caught exceptions for the type check.
- Known skip: the NER test needs a spaCy model that is not installed here.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Claims jobs that find no PostgreSQL connection are now retried with the existing backoff and attempt limit, instead of failing for good. Other database errors keep their handling. Two job types were not safe to run again and now are: an alert that was delivered is no longer sent again because its record could not be written, and a review notification waits for its 15-minute reservation to end instead of using up its attempts. Tests cover an outage and a PostgreSQL restart on a real server. Merges after PRs 6031 and 6053.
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
