---
id: TASK-17866
title: Compare PostgreSQL timestamps by instant in Media clones and workspace notes
status: Done
labels:
- backend
- postgres
- bug
- sharing
references:
- tldw_Server_API/app/core/DB_Management/media_db/repositories/clone_snapshot_repository.py
- tldw_Server_API/app/core/DB_Management/chacha/research_quick_notes.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The logical-copy hash of operation-owned Media clones kept the PostgreSQL session zone's offset, so one instant hashed differently from one zone to another. On a server outside UTC, a snapshot holding UTC text (as the clone tests do), or a session zone that changed between staging and publication, made insert replay, readiness and confirmation raise ConflictError. A clone read and written in one unchanged zone hashed consistently. Separately, workspace note reads mixed a TIMESTAMPTZ and a TIMESTAMP last_modified in one CASE: reads and writes disagreed about the zone on every server, and a non-UTC server shifted the stored UTC time.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The clone snapshot repository tests pass against a UTC and a non-UTC PostgreSQL server
- [x] #2 A regression test runs the clone insert, replay and confirmation under a non-UTC session timezone
- [x] #3 Clone hashes computed on UTC servers do not change
- [x] #4 Workspace note reads and writes return the same last_modified on UTC and non-UTC PostgreSQL servers
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Both changes restore the intended value of existing columns; no schema, API shape or durable rule changes.
Upgrade note (CHANGELOG): a clone staged but not published before the upgrade on a non-UTC server stays unpublished, because its stored hash used the old offset. UTC servers keep their hashes. No legacy-hash fallback was added for that short window.
Test servers need a locale whose LOWER() folds non-ASCII letters: with initdb --locale=C, test_postgres_clone_promotion_reuses_a_lower_only_fold fails for that reason alone.
Verified on private PostgreSQL 18 servers (en_US.UTF-8): clone repository PostgreSQL tests 19 passed on America/Los_Angeles and 19 on UTC; workspace note edits 17 PostgreSQL tests passed on America/Los_Angeles and all 33 on UTC. mypy and ruff ratchets, Bandit, pre-commit and the static lint suite pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Zone-aware timestamps are converted to UTC before the clone logical-copy hash, so the PostgreSQL session zone no longer changes it. The workspace note projection reads the zoneless workspace time as UTC, and create and update return notes through that projection, so reads and writes agree. Regression tests run in a non-UTC session through the pg_non_utc_database_config fixture.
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
