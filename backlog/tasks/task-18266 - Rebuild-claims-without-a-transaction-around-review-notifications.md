---
id: TASK-18266
title: Rebuild claims without a transaction around review notifications
status: Done
labels:
- claims
- database
- data-loss
dependencies:
- TASK-18265
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
rebuild_claims_for_media calls store_claims inside its own transaction, and store_claims also records and dispatches review notifications. Delivery can start before the commit and find no notification rows, and on PostgreSQL a failed notification write rolls the new claims back while the rebuild reports ok with an inserted count. Use store_claims(replace=True) instead. Builds on TASK-18265 (PR 6071) and must merge after it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed notification write keeps the rebuilt claims on SQLite and PostgreSQL
- [x] #2 Review notifications are dispatched only after the rebuilt claims are committed
- [x] #3 A failed rebuild raises and leaves the old claims active
- [x] #4 A rebuild that finds no claims still clears the old ones
- [x] #5 The rebuild still reports how many claims it deleted and inserted
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR check: ADR required: no. This restores the intended behaviour of one rebuild and reuses store_claims(replace=True) from TASK-18265; it sets no new persistence rule.
Both effects were reproduced on the rebuild service first. PostgreSQL: a refused notification write kept the old claims while the rebuild reported ok with an inserted count. SQLite and PostgreSQL: dispatch ran before the commit and saw no notification rows. store_claims now also returns the number of deleted claims through counts, read inside the transaction, because a separate count could race with another replacement.
Review (Opus, three rounds): a failed replacement now raises the original error, and the worker loop did not catch PostgreSQL driver or backend errors, so one of them would have ended the only worker thread. The worker now records any error as a failed rebuild, and a failed health write is only logged. This covers criterion 4 of TASK-17890. Its criterion 1 is still open: the worker has no owner scope, so with row security forced every PostgreSQL rebuild is skipped as media not found.
Verification (Python 3.12, private PostgreSQL 18 in UTC): the persistence tests passed on both databases (52). All Claims tests plus the claims write and FTS tests, on the first commit a75887a5d67: 1855 passed and 7 failed under heavy load; none of the 7 is in changed code. 5 passed when rerun, and 2 passed only with longer process time limits. The 42 related Claims test files on the final code 7be9bfabe85: 943 passed, 35 skipped. Live server on SQLite and PostgreSQL, all checks passed; the unfixed base failed the refused notification write check. On PostgreSQL the live worker was given its owner's scope by a wrapper outside the repository, standing in for TASK-17890. Static lint suite, ruff and mypy ratchets, Bandit and shard coverage passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Background claims rebuilds call store_claims(replace=True) without a transaction of their own, so review notifications are recorded and sent after the commit and a failed notification write no longer discards the new claims. Failed rebuilds still keep the old claims, and a database error no longer ends the rebuild worker.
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
