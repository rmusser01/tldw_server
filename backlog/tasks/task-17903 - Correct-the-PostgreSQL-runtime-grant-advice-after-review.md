---
id: TASK-17903
title: Correct the PostgreSQL runtime grant advice after review
status: Done
labels:
- postgres
- docs
- db
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review of TASK-17902 (PR #6001) left five minor points: the refusal says the guide lists the grants for writing, which is only partly true; the guide does not say who can run the schema access grant; the TASK-17902 record claims the document generator message separates hidden from absent tables; a role without access to schema public still gets a generic error; and a data table job can show its owner the raw ChaChaNotes error.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A role without access to schema public is refused with the grant to run, with or without table grants
- [x] #2 The refusal no longer says the guide lists every grant for writing
- [x] #3 The guide says the schema access grant needs the schema or database owner, and the published copy matches
- [x] #4 The TASK-17902 record states the document generator limit
- [x] #5 A data table job that cannot open ChaChaNotes or read its chat messages stores a fixed error code, logs the detail and stays retryable
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. This corrects error messages, an operator guide and a job error; authority rules are unchanged. Depends on PR #6001.
The schema access check runs only after a failed open, waits at most one second for a connection and never replaces the original error. It first ran on every open; review found that this broke migration tests with simple backends, and that an unlimited wait could hide the real error during an outage.
Verified on a private PostgreSQL 18 cluster and SQLite. Each behaviour test failed before its fix. On the final code 517 focused tests pass. 14 fail, with the same errors on the PR #6001 head without this change: caller-count ratchet, persona exemplar, note attachment v59, v52, v61 (2), v66 (2), v77 (3) and behaviour snapshot (3). A further 106 ordinary-role and catalog tests passed one fix earlier; the affected ones were rerun. The function-size ratchet also fails, only for functions not touched here. Bandit on the changed app files: 0 findings before and after. Opus reviews: all findings fixed.
Not run: the full suite.
Follow-up: a pool checkout without a timeout can still raise a raw PoolTimeout, whose text can become a data table job error. The fix belongs in the shared PostgreSQL backend.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A role without access to schema public is now told to get GRANT USAGE ON SCHEMA public, with or without table grants. The refusal and the guide no longer imply that they list every write grant, and the guide says who can grant schema access. A data table job that cannot open ChaChaNotes or read its messages stores chat_database_unavailable, logs the detail and stays retryable. The TASK-17902 record states that the document generator refusal always names all four tables.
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
