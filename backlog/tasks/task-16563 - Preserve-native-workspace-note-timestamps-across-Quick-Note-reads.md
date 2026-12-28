---
id: TASK-16563
title: Preserve native workspace note timestamps across Quick Note reads
status: Done
labels:
- workspace
- postgresql
- notes
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
On dev the Quick Note join changes the PostgreSQL type of unlinked workspace timestamps. The clone reader fixture also lacks read access to the joined tables. Restore read consistency without altering production grants or exposing another tenant's notes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Read, list and unchanged edits retain ordinary timestamps on SQLite and PostgreSQL.
- [x] #2 Linked notes follow the latest modification and sort correctly alongside native notes.
- [x] #3 A restricted test reader sees the owner's note and cannot see a different tenant's workspace or clone.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ADR required: no. Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md and Docs/ADR/160-owned-workspace-sync.md retain existing checkout and ownership boundaries. Reproduced 12 timestamp mismatches and SQLSTATE 42501 in clone isolation on dev 84fb04e01d4 and the #5748 integration. Plan: reproduce, restore timestamp consistency, correct only the reader fixture, then verify both backends and tenant isolation.
A new mixed-list regression failed on PostgreSQL before the fix. SQLite and PostgreSQL now agree on unlinked read, list and edit results. The clone isolation fixture checks the native timestamp and both permitted and cross-tenant reads. The final projection passed 109 checks, and the trial with #5622 and #5748 passed 175. Ruff, mypy and Bandit found no new issues. No schema, operator grants or external API documentation changes are needed. No skipped cases or known blockers in these runs.
Review follow-up: cast w.last_modified AT TIME ZONE 'UTC' inside PostgreSQL CASE projection (keeping native_last_modified raw), upgraded timestamp test with real update_note() + non-UTC America/Los_Angeles session coverage, and expanded restricted clone-reader test with linked canonical notes and owner snapshot reads.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Return ordinary workspace timestamps in the form stored by the database. Keep linked-note ordering and strip the private projection column from returned rows and clone snapshots. Grant only the temporary PostgreSQL test reader SELECT on the two new join targets.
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
