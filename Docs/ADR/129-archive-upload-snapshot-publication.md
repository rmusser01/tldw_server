# ADR-129 Archive upload identity and publication order

**Status** Proposed

**Date** 2026-12-03

**Related tasks** TASK-15721.2126 and TASK-15721.2128

## Context

Two uploads to one source may both be accepted before a worker runs. Each has
its own uploaded bytes. Jobs and the ingestion catalog can use different
databases. A worker can receive the same job again after losing the queue
acknowledgement for a committed publication.

## Decision

Commit the archive artifact and an intent to enqueue its snapshot together in
the ingestion catalog. Each upload gets a distinct Jobs request keyed by the
source and staged snapshot IDs. The API attempts dispatch immediately. While
running, the ingestion worker also polls the outstanding intents in pages.
Re-enqueue uses the same key even when a previous queue response was lost.

Use the staged snapshot ID to order publications within the source. Serialize
publication on the source state row. Verify the job owner, source, staged
snapshot and artifact association. After extraction, check the current
publication head under the lock. If a newer snapshot has already published,
return a superseded result for the older snapshot. Otherwise apply the diff
and commit the snapshot result and publication head before acknowledging Jobs.
Keep the terminal upload record with the source so replay can return its
recorded result after raw artifact retention expires.

For an upload whose source publication is still pending, the worker and cleanup
service check the owner-scoped Jobs receipt, including archived Jobs. A
confirmed cancellation or final failure makes the raw file eligible for failed
upload retention. Recheck the stage under the same source lock before recording
that result. Keep inputs for queued, running, requeueable or unconfirmed Jobs.

Unbound manual and pre-upgrade jobs use the latest staged legacy snapshot.
With only bound uploads waiting, they complete with no work. All workers and
cleanup services should be upgraded together before accepting new uploads.

## Consequences

An ambiguous enqueue acknowledgement can return HTTP 202 with
`pending_enqueue`. Recovery requires a running ingestion source worker and
available domain and Jobs databases. Artifact retention may remove old payloads
while compact terminal receipts persist with the source. An interrupted worker
finishes an in-flight publication or drains an extraction thread before
releasing its lease and removing temporary text.

The source catalog and the notes or media sink may commit to different stores.
A process crash between a sink write and the catalog commit remains a recovery
boundary. The replay guarantee covers committed publications. TASK-15721.2130
tracks sink reconciliation and lease interruption across these stores.

## Alternatives

Picking the newest staged upload at dequeue loses the association between an
accepted request and its file. Exclusive admission would reject an independent
upload while another was waiting. [ADR-003](003-jobs-vs-scheduler-default.md)
establishes Jobs as the owner of user-visible work.
[ADR-094](094-jobs-resource-admission-and-domain-publication.md) establishes the
domain-side fence and replay pattern for exclusive Jobs. Independent archive
uploads use their existing catalog snapshot identity as the ordering authority.
