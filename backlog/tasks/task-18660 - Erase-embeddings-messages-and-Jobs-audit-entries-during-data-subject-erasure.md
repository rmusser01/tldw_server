---
id: TASK-18660
title: Erase embeddings messages and Jobs audit entries during data-subject erasure
status: Done
labels:
- jobs
- embeddings
- privacy
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a data-subject erasure two stores still hold the user's text or records. Handled embeddings messages are acknowledged but never removed from the Redis streams, failed ones stay in the dead-letter streams, and requeue keys have no expiry. The optional jobs_audit.db keeps the user's entries.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A handled embeddings message leaves its stream, and workers remove those that earlier versions left
- [x] #2 An erasure deletes the user's messages, dead letters, checkpoints and requeue keys from Redis
- [x] #3 An erasure deletes the user's entries in jobs_audit.db, also when auditing is off by now
- [x] #4 Other users' messages are unchanged and their waiting work still runs
- [x] #5 A Redis that is set up but unreachable fails the erasure, and a server without Redis can still erase
- [x] #6 ADR-374 no longer lists the two gaps
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: yes. ADR path: Docs/ADR/374-data-subject-erasure-of-background-jobs.md (points 8 to 10). Reason: extends its rule for privacy to two more stores.
Lands after TASK-18620 (PR 6108), which adds the background_jobs category.
The user chose on 2026-12-29 that an erasure deletes failed messages.
Known limits are listed in ADR-374, among them audit entries about a renewed lease, which hold a job number and a time but no owner.
Verification: each gap had a failing test first. On the final code the Redis, dead-letter and recovery tests of the embeddings passed (150), the Jobs erasure and audit tests on SQLite and PostgreSQL (65), and the admin request tests with the Redis settings tests (239). Wider runs before the last review fixes: all embeddings tests 1017 passed, admin, infrastructure and related tests 1167, audit and lint tests 899. Every failure there was rerun. Two Hypothesis time limits were caused by the loaded Mac and pass alone. 24 came from a temporary folder outside the approved roots and pass inside one. The other 16 (test_engine_import_guard, test_review_findings_hardening and 14 growth limits in tests/lint) fail with the same messages on base 852e8932d7a. The growth limits showed three additions by this change, which were moved instead of raising the limits. mypy ratchet, static lint suite, Bandit and pre-commit report nothing new. Not run: a live server with a real embeddings worker process.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Embeddings workers delete a message from its Redis stream once it is handled, and remove what earlier versions left when they start. The background_jobs category of a data-subject erasure now also deletes the user's waiting messages, dead letters, checkpoints and requeue keys from Redis, and the user's entries in jobs_audit.db and its retry file. Other users' messages stay and still run. A Redis that is set up but unreachable stops the erasure, and a server without Redis can still erase.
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
