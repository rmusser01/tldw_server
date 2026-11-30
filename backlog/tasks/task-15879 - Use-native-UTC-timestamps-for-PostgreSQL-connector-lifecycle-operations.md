---
id: TASK-15879
title: Use native UTC timestamps for PostgreSQL connector lifecycle operations
status: In Progress
labels:
- backend-audit
- media-and-retrieval
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
During TASK-15721.2610 verification, the real AuthNZ asyncpg connection rejected generated timestamp strings when starting a source sync or writing an item binding, and rejected an offset-aware cutoff when consuming OAuth state from a timestamp-without-time-zone column. Preserve the SQLite representation and public response contracts while binding timestamps appropriate to the declared PostgreSQL columns.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On a native AuthNZ PostgreSQL connection and SQLite, reserve, start, finish and retry a source sync through its normal connector lifecycle, and round-trip default and supplied item binding timestamps.
- [ ] #2 A fresh OAuth state is consumable exactly once, while expired state remains rejected on both storage backends. Cover UTC offsets and historical timestamp representations where the existing interfaces accept them.
- [ ] #3 Check the remaining connector lifecycle writes and cleanup paths that use the same timestamp columns. Verify a complete PostgreSQL source lifecycle with the independent JSON and Gmail fixes applied.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found while verifying TASK-15721.2610 and TASK-15721.1262. The local PostgreSQL 18 fixture reproduced three native parameter errors. Implement on codex/connector-postgres-lifecycle-time, with a separate PR and current JSON serialization kept compatible.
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
