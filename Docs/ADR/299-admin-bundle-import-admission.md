# ADR-299: Admin backup bundle admission

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** not backfilled
**Decision owner:** Server maintainers, pending review
**Related task:** TASK-15721.1523 and TASK-15721.1524
**Related spec/plan:** [Database exports and imports](../Product/DB_Exports_SQLite_PRD.md)

## Decision

Admit a dataset restore only after every declared dataset has one verified staged file within the configured byte, member and disk budgets and all required safety snapshots have succeeded.

## Context

A successful dry run should predict which files will be restored. Comparing dataset lists alone cannot detect duplicate ZIP entries or extra files. A compressed file's size does not predict how much disk space extraction needs. Taking the next snapshot after an earlier restore can also leave an operator with a partially applied bundle.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Apply a fixed compression ratio limit | Valid databases containing many empty pages can compress unusually well. |
| Extract all members and then validate the manifest | Undeclared files can consume staging capacity before validation. |
| Skip a dataset whose safety snapshot failed | Operators could mistake a partial migration for a complete import. |

## Consequences

A dry run checks all requested datasets without creating safety snapshots. Execution must create those snapshots before writing any live target. Existing snapshots can remain in the inventory after an admission failure. A restore failure still uses the existing rollback and error reporting path. This policy does not provide a transaction across independent databases.

The endpoint counts uploaded bytes before each write. Archive validation bounds metadata reads and the sum of member sizes. Each streamed member must fit its allocation and match the declared integrity information. Space estimates account for shared local volumes. Concurrent writers and remote PostgreSQL storage can still exhaust available space.

[ADR-079](079-explicit-postgresql-database-recovery-scope.md) continues to govern whole-database recovery. The same archive budgets apply to that scope. Its platform authorization, offline handoff, client inspection and safety snapshot remain mandatory.

## Follow-up

Keep this proposal open for maintainer review of the limits in the product document. The defaults leave room for the documented 10 GB exports.
