# ADR-156 · Recover Chatbook imports from staged results

**Status:** Proposed
**Date:** 2026-12-10
**Backfilled from:** Not backfilled
**Decision owner:** Chatbooks maintainers
**Related tasks:** TASK-15721.1126 and TASK-15721.1127
**Related guide:** [Chatbooks Jobs worker migration](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Product/Chatbooks_Jobs_Worker_Migration.md)

## Decision

Keep a private per-import write intent and result on the shared Chatbook staging filesystem. After redelivery, the current Jobs lease holder may publish a finished result. A surviving write intent without a result marks an interrupted import as failed and preserves its archive for inspection.

## Context

One import can commit independent notes, conversations, media, or account settings. The rename conflict policy can legitimately create another copy on each call. After an unexpected process exit, neither a Jobs lease nor a count of existing destination rows identifies which writes ran.

Jobs owns delivery and lease identity. Chatbooks owns the archive and its business result. This follows the boundaries in [ADR-003](003-jobs-vs-scheduler-default.md), [ADR-058](058-jobs-completion-row-identity.md), and [ADR-094](094-jobs-resource-admission-and-domain-publication.md).

## Alternatives considered

| Approach | Consequence |
| --- | --- |
| Rerun every expired claim | Repeating an independently committed rename can create another note or conversation. |
| Hold a Jobs row lock throughout extraction and restore | A large import would block cancellation, redelivery and other SQLite Jobs writes for the full read. |
| Commit all destinations and Jobs together | Chatbooks supports independent database and filesystem destinations without a common transaction. |

## Consequences

A reader keeps the staged input until synchronous work exits. Managed and standalone workers must share staging storage that supports native file locks and atomic rename. A private result survives a lost acknowledgement. Receipt and input cleanup follow a durable business outcome under the reader lock.

If the process dies after recording its intent, recovery cannot distinguish an interrupted first write from a completed destination write. The failed business record exposes that uncertainty. Operators can inspect the archive and affected destinations before choosing a new import. Scheduled cleanup preserves the archive while this history exists.
