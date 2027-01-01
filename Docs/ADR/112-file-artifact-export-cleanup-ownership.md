# ADR-112: File export cleanup survives retirement

**Status:** Proposed
**Date:** 2026-11-30
**Decision owner:** File artifacts maintainers
**Related tasks:** TASK-15721.1307 and TASK-15721.1308
**Related runbook:** [File artifact exports](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Operations/File_Artifacts_Exports_Runbook.md)

## Decision

Collections retains an owner-scoped reference to each retired temporary export until removal succeeds, the file is already absent, or another live export owns its pathname.

## Context

An export can expire, be consumed once, be replaced, or be explicitly deleted with its artifact. Filesystem removal can fail independently of the database transaction. The public artifact may already be gone when the collector retries. Historical writers also reused one physical filename across publications.

## Implementation

New URL exports have unique physical filenames and generation identifiers. The existing file export collector uses the same per-owner Collections database as the publisher and download route. It compares the artifact, generation, pathname and observed expiry and holds the database claim through unlink. A hard delete or replacement transfers the cleanup reference in the transaction that retires the public row. One-time downloads of historical filenames take a temporary copy before claiming their observed generation.

## Alternatives considered

Keeping the cleanup reference solely on the public artifact would lose it on hard delete or replacement. Comparing metadata after unlink would let a stale scan delete freshly published bytes. Giving each removal its own Job would add scheduling and ownership machinery to an existing per-owner maintenance worker.

## Consequences

When removal temporarily fails, the local file and its cleanup reference survive until the next successful collection. An interrupted database transaction after physical removal can safely retry and confirm absence. SQLite holds its write reservation and PostgreSQL holds the relevant row lock during unlink. Historical downloads can temporarily require one extra file-sized allocation. Enable periodic collection to recover interruptions. Path resolution and backend selection follow [ADR-020](020-db-management-per-user-paths-and-content-backend.md).
