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
- [x] #1 On a native AuthNZ PostgreSQL connection and SQLite, reserve, start, finish and retry a source sync through its normal connector lifecycle, and round-trip default and supplied item binding timestamps.
- [x] #2 A fresh OAuth state is consumable exactly once, while expired state remains rejected on both storage backends. Cover UTC offsets and historical timestamp representations where the existing interfaces accept them.
- [x] #3 Check the remaining connector lifecycle writes and cleanup paths that use the same timestamp columns. Verify a complete PostgreSQL source lifecycle with the independent JSON and Gmail fixes applied.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Found while verifying TASK-15721.2610 and TASK-15721.1262. The local PostgreSQL 18 fixture reproduced three native parameter errors. Implement on codex/connector-postgres-lifecycle-time, with a separate PR and current JSON serialization kept compatible.
Implemented in [PR #3868](https://github.com/rmusser01/tldw_server/pull/3868) against `dev` for the [backend audit](https://github.com/rmusser01/tldw_server/pull/3730). The 179-case connector suite passed with zero skips, including 14 new parity cases on SQLite and a real AuthNZ PostgreSQL 18 connection with a Pacific session timezone. On pristine `c5549047dd`, 10 of the 14 regression cases failed. A separate SQLite regression caught an expired OAuth state one microsecond before the cutoff; equality and later instants now succeed on both backends. The combined connector suite passed 70 cases with zero skips, including fresh public source creation, nested JSON, UTC bindings and guarded Gmail completion. On the published implementation `bdd13c7b76` combined at `2390ce049c` with [Gmail #3862](https://github.com/rmusser01/tldw_server/pull/3862) (`8132e1bdae`) and [connector JSON #3866](https://github.com/rmusser01/tldw_server/pull/3866) (`ccecc58660`), both native Jobs worker smoke cases passed. PostgreSQL Jobs and AuthNZ ran with SQLite Media and PostgreSQL Media. In each case a two-page Gmail sync and checkpoint replay preserved message identities, versions, labels, and cursor. Only external Gmail transport was simulated. Both changed Python files compiled. Ruff matched its two pre-existing findings. Production Bandit found zero issues, and all 37 raw test findings were B101 pytest assertions. The new test file passed Ruff lint and formatting and Bandit with B101 excluded. The existing AuthNZ PostgreSQL timestamp and SQLite text representations and public formats are preserved, so no migration, public documentation update, or new ADR is required.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The connector repository now binds timezone-naive UTC datetimes to native PostgreSQL TIMESTAMP columns for OAuth, sync jobs, state, item bindings, references, and receipt pruning. It preserves supplied SQLite timestamp text and compares historical offset-bearing OAuth and receipt times at microsecond precision. The verified public status, failure, retry, and Gmail worker replay paths pass on the corresponding database backends.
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
