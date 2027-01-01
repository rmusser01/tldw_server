---
id: TASK-15881
title: Preserve unified evaluation chains during SQLite to PostgreSQL migration
status: In Progress
labels:
- backend-audit
- database
- evaluations
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The evaluations migration CLI on dev 37c94bba52 stops before copying rows. Its generic table sorter treats evaluations_unified.parent_evaluation_id as a dependency cycle. PostgreSQL 18 also lacks 22 of the 36 SQLite unified evaluation columns and three source tables. The existing migration integration test catches every exception and reports a driver skip, including on the live project fixture. This was discovered while verifying the independent G-Eval fixes in PR #3912.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Migrate a current SQLite store with parent and child evaluations into the repository-provisioned PostgreSQL fixture. Preserve the relationship, user data and supported metadata across input order and batch boundaries.
- [x] #2 Classify every source table and column using the supported SQLite and PostgreSQL schemas. Preserve supported state and diagnose unsupported state before modifying existing target rows. Cover rollback and a repeat invocation.
- [x] #3 Restrict infrastructure skips to fixture unavailability. A migration regression against an available database must fail the CLI test. Include the current source schema and a populated evaluations_unified row in the integration control.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reproduced independently on pristine dev, PR #3912 and the combined checkout with PostgreSQL 18. The original CLI test reported a skip in all three. In isolated diagnostics, removing only the self-edge exposed a missing webhook_deliveries table. Exercising a populated unified row then reached PostgreSQL undefined-column SQLSTATE 42703. The SQLite chain fixture passes foreign_key_check. PR #3737 changes workflow migration. This follow-up concerns the evaluations path.

Started on `codex/preserve-unified-evaluation-migration-15881` from dev at `ed36f0dfe2`. Migrate source evaluation data in a stable snapshot into the supported PostgreSQL schema, including valid child-before-parent chains and SQLite-specific metadata. Preflight unsupported input before target writes, prove rollback and repeated imports, and distinguish infrastructure unavailability from migration failures on the real CLI.
Plan: reproduce the current schema on the repository PostgreSQL fixture, align and validate evaluation-owned storage inside one transaction, then exercise rollback, repeat migration and adjacent migration suites. ADR assessment: ADR-020 governs content storage and ADR-013 covers preserved soft deletes. This repairs the existing schema contract; no new ADR is required.
Verification on PostgreSQL 18: 69 migration/CRUD/compatibility tests passed with zero skips, including 12 CLI regressions. Frozen dev failed all seven initial cases with the falsely reported dependency cycle. Additional regression probes exposed a dropped generated column, unrelated webhook run events, and nontransactional sequence resets. The fixes preserve source snapshots, current and v5 identities, timestamps, rate-limit settings and delivery history. Rollback covers rows, schema upgrades and sequence positions. Optional SQLite-only tables now need explicit handling; the deployment guide documents source/target scope.
Implementation and native verification are in [PR #3916](https://github.com/rmusser01/tldw_server/pull/3916) against dev, source commit `d59d8eac78f4e96b55708c9c2c0ac76242b0ef69`. PostgreSQL 18: 69 migration, storage and CRUD tests passed with zero skips, including 12 CLI regressions for snapshots, old PostgreSQL tables, parent chains, generated columns, future ledger versions, source ownership, explicit skips and rollback. The shared webhook writer still accepts external evaluation events. All 15 backlog gates passed. Three Python files compiled, Ruff introduced no diagnostics and scoped Bandit reported zero findings. The SQLite version ledger remains source-local. Optional SQLite-only tables require explicit operator handling, as documented. Status stays In Progress until merge.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Migrates current SQLite evaluations, legacy rows and child-first evaluation chains into PostgreSQL from one stable snapshot. The CLI preserves application state, rejects incompatible schema or ownership scope before replacing rows, and rolls back both rows and sequence changes. PR #3916 is open against dev.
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
