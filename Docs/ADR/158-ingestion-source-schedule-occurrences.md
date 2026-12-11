# ADR-158 Ingestion source schedule occurrence recovery

**Status** Proposed

**Date** 2026-12-10

**Related task** TASK-15721.1194

## Context

A source catalog and its Jobs queue can use separate databases. Several schedulers can observe the same due source. A process can lose its queue response after committing a job, and an operator can change the queue name while the scheduler is offline. Manual syncs and scheduled syncs both update source progress. Completed jobs can move to archive storage.

## Decision

Reserve the source's scheduled UTC slot and queue under the catalog's existing source-state and source locks. Keep one cursor per source. The first scan of an enabled schedule can run immediately. An existing permanent-key scheduled job supplies the initial cadence anchor. Check all of the owner's historical queues for active work before advancing. Coalesce missed intervals to the most recent due slot. Manual syncs retain independent admission.

Release the catalog lock before submitting work. Use Jobs' owner-scoped idempotent operation for the source and slot, with the source as its operation scope. The receipt is the acknowledgement for the committed intent. Read the receipt on the next scan, including after archival. A queued or running scheduled job keeps the next occurrence waiting. Workers retain responsibility for source enablement, ownership and publication.

Give an unsubmitted slot at least one day or one source interval for dispatch, whichever is longer. Pin that deadline when reserving the slot and set receipt expiry to 30 days after it. Jobs requires at least 30 days of remaining retention for a fresh admission and checks replay before applying that rule. A delayed request therefore has a fixed admission deadline. Once a missing receipt and the elapsed deadline establish that an old intent cannot admit fresh work, the scheduler can reserve the latest due slot. Normal terminal archive and receipt cleanup can proceed.

## Consequences

A restart or a lost acknowledgement can resume the same occurrence in its original queue. A prolonged outage coalesces unsubmitted work. The source retains one small row, and Jobs can retire historical receipts under its existing policy. Deploy the additive catalog table and drain older schedulers before starting updated replicas. A source disable can race a dispatch already authorized by a committed reservation. The worker checks the current source state before it claims work and publishes.

This applies the Jobs routing and publication ownership decisions to recurring sources and extends the ingestion catalog intent pattern with a finite dispatch deadline. [ADR-003](003-jobs-vs-scheduler-default.md) · [ADR-094](094-jobs-resource-admission-and-domain-publication.md) · [ADR-129](129-archive-upload-snapshot-publication.md) · [ADR-130](130-ingestion-source-attempt-and-sink-recovery.md)
