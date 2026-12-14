# ADR-327: Keep expired Chatbook archive paths until cleanup finishes

**Status:** Proposed
**Date:** 2026-12-14
**Backfilled from:** not backfilled
**Decision owner:** Chatbooks maintainers
**Related task:** TASK-15721.3618
**Related spec/plan:** [Chatbook cleanup API](../API-related/Chatbook_API_Documentation.md#16-cleanup-expired-exports)

## Decision

Treat an expired Chatbook export with a nonempty `output_path` as pending physical cleanup until removal succeeds, the file is absent, or a live export owns the same path.

## Context

The Chatbook job table and the filesystem can fail independently. An expired archive may remain after an unlink failure or a process restart. A completed queue job records successful production of the archive. Its result cannot restore an expired download. [ADR-112](112-file-artifact-export-cleanup-ownership.md) proposes a similar ownership rule for Collections exports.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Leave failed unlinks marked completed | A completed job can still offer a download when the separate time check is disabled. |
| Discard the path at expiry | The next sweep cannot find the file after an interruption. |
| Create a separate cleanup queue | The existing per-user job table and scheduled sweep already provide durable storage and retries. |

## Consequences

The per-user store follows [ADR-020](020-db-management-per-user-paths-and-content-backend.md). The collector marks the job expired and clears the download URL before attempting removal. Both manual and scheduled sweeps visit jobs in bounded pages ordered by job ID. A failed deletion leaves the path for a later sweep. If the final database update fails after removal, a retry confirms absence without counting the deletion twice.

Old expired rows that still have paths participate in cleanup. A live job using the same stored path keeps its file. Unmanaged paths and persistent filesystem failures require operator attention and remain eligible for a later sweep. No schema migration or worker change is required.
