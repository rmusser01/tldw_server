---
id: TASK-16498
title: ChaCha - Reconcile stale PostgreSQL full-text search test doubles with the
  current stores
status: Done
labels:
- postgres
- tests
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The expanded TASK-16493 PostgreSQL suite exposed failures in test_chacha_postgres_fts.py. Check against the pre-change code, distinguish any regression from fixture drift, and retain meaningful assertions.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Show whether the failures predate the cold-start change and identify their cause.
- [x] #2 Repair stale fixture wiring where applicable and verify the affected checks.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Test coverage only. No new ADR.
Thirteen full-text tests constructed CharactersRAGDB with __new__ and omitted the immutable product owner read by the existing deletion authority check. Supply an owner independently of the writer id.
The baseline fixture bypasses __init__ and never sets _owner_user_id. The existing require_existing_product_owner call reads it before dispatching any search query. No product search changes. All 41 tests passed after supplying the owner on the fixture. Sorted the test imports and updated annotations for Ruff. Bandit shows no new issues. Evidence and plan results in Docs/superpowers/evidence/TASK-16495/README.md.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Restored owner-aware PostgreSQL search test setup and kept all existing assertions.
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
