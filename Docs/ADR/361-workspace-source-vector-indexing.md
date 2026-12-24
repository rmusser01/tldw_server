# ADR-361: Explicit workspace source vector indexing

**Status:** Proposed
**Date:** 2026-12-19 (revised 2026-12-20)
**Backfilled from:** not backfilled
**Decision owner:** Workspace requester
**Related task:** TASK-12020.45
**Related spec/plan:** [Design](../superpowers/specs/2026-12-19-workspace-source-vector-indexing-design.md) and [implementation plan](../superpowers/plans/2026-12-20-workspace-source-vector-indexing.md)

## Decision

Run an explicitly confirmed owned-source indexing request as one durable
`workspace_source_reindex` Job on the configured media ingest worker. Jobs
owns admission and attempts. Media owns ordered, verified publication.
Workspace presents both through its existing source status contract.

## Context

Publication turns a clone into ordinary recipient-owned content. Copying,
opening, polling and text search are not permission to send that text to
a provider. Missing vectors do not imply work in progress. A successful
Job is neither a durable index nor evidence that it remains usable.
The same owner can reference one Media item from multiple workspaces,
and Jobs, Media and persistent Chroma need not share a transaction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Dispatch the existing Media embeddings API | Its Redis Streams delivery is not available on every self-hosted installation. |
| Embed while cloning or start an API background task | Couples copy success to provider access or loses durable recovery and explicit consent. |
| Dedicated workspace worker, index or queue database | Duplicates established ingest, Jobs and retrieval infrastructure and adds an operator dependency. |
| Infer readiness from Jobs success or scan Chroma on every read | History expires, vectors can disappear and status reads must be bounded and provider-free. |

## Boundaries and invariants

1. **Authority and consent.** Require authenticated ownership, an active
   workspace and exact current source, plus the explicit
   `workspaces.sources.index` grant (default admin and single-user principal;
   grant deliberately to other roles). The `embeddings.create` rate limit
   is not a grant. Bind confirmation to content, provider, model, dimensions,
   destination, credential scope and policy revisions. Enforce both at
   admission and execution. Never switch provider, endpoint or billing scope
   silently. Reject unsupported dimensions, incompatible model spaces and
   over-budget input before paid work. Embedding calls apply
   [ADR-030](030-configured-local-llm-egress-policy.md): only the exact
   `embedding_api_url` of a server-configured `local_api` deployment gets a
   scoped egress exception. Any other endpoint stays under the ordinary policy.
2. **Admission and deployment.** Use [ADR-003](003-jobs-vs-scheduler-default.md)
   and [ADR-094](094-jobs-resource-admission-and-domain-publication.md).
   One active indexing Job per owner initially; reuse equal commands,
   conflict on different active work. Resolve the deployed ingest queue,
   not a hardcoded default. Isolate acquisition on the reserved
   `workspace-vector-v1-<base>` logical queue in the same upgraded worker
   process. Heartbeats alone cannot exclude unregistered old consumers.
   Require fresh worker capability and persistent storage evidence for
   new work. Pin the admitted queue and both Jobs
   authority and Media generation. Bound input, provider batches, concurrency
   and deadlines as specified in the design. No Redis dependency.
3. **Recovery.** Distinguish initial admission, explicit retry after failure
   or cancellation, and explicit rebuild after confirmed loss of a successful
   publication. A storage-only recheck cannot invoke a provider. Jobs records
   the exact predecessor and immutable successor across queues. Generic
   creation, bulk retry, reactivation or quarantine release must not bypass
   that rule. Lease recovery of a live attempt is not user consent to start
   a new terminal attempt. Under the Jobs resource lock cancellation and
   entry into publication are mutually exclusive. Reject late single or
   bulk cancellation. After that cutoff reconcile under the storage guard
   against committed proof or fence the abandoned generation before failure.
   Block successors during uncertain settlement. A random name stored with
   the data, not its path or signing key, decides which worker may reconcile.
   If none can, only an operator may end the attempt, after its lease expired
   and as a possibly charged failure. Do not promise exactly-once external
   billing.
4. **Publication.** Extend the existing [Media journal](123-media-embedding-publication.md)
   under the [storage session](095-coordinated-chroma-sdk-storage-lifetimes.md).
   Persist undo rows and the exact attempted IDs before mutation. Read back
   and verify the entire candidate before making it visible. Atomically
   record the successful generation and revision-bound proof and retire
   rollback data. Restore by attempted ID even when metadata is corrupt.
   Unresolved recovery blocks reads. A status read, search or admission
   first undoes an abandoned write, or finishes an abandoned deletion, under
   the storage guard, which it cannot take from a live writer. The proof
   holds a digest of the stored vectors, so a recheck detects changed
   values. Deletion is a newer empty
   generation without undo rows or a size limit. It fences older work from
   the moment it is armed, before any row goes, and recovery finishes it;
   deletion, replacement, content changes and resets invalidate stale proof,
   and lead to a freshly confirmed initial index. Title changes do not:
   vectors hold chunk text only. The previous release can keep writing the
   journal, and doing so invalidates proof.
   Include explicit deletion and compactor cleanup. Domain replay cannot
   rely on retained Jobs or same-count writes. Legacy readback without
   independently established content, route and preprocessing provenance
   cannot certify compatibility; require fresh explicit indexing.
5. **Retrieval.** Only search with a compatible model space and current
   selected-media generation snapshot. Revalidate under the actual search
   guard after asynchronous query embedding. No network calls under that
   guard. Reject mixed or changed spaces instead of ranking incomparable
   vectors. Preserve text and citation access independently. The first pass
   of a request hashes the source text and later passes compare a marker; on
   PostgreSQL, which has no version trigger, an update from outside the
   application that keeps the chunk version goes unnoticed until the next
   request. Documents already used for an answer stay listed after a later
   pass withdraws the pin, with the diagnostic.
6. **Projection.** Share one source projection between status and context,
   including authorized actions and selected-source coverage. Readiness
   is independent of job activity. Only genuine active work drives polling,
   processing totals and spinners. Keep the clone receipt historical.
   While the feature is off, omit vector fields and keep ordinary readiness.

## Consequences

The first release favors bounded per-owner work over throughput. It needs
Jobs admission/worker capability changes, additional Media journal tables
and coordinated rollout of readers and writers. Unsupported deployments
remain text-only with actionable explanations. A user can check storage
without authorizing a provider request. Previously published content is
not removed by an unsuccessful replacement.

This is a separate ingest command, not a change to the
[ADR-022 Media API](022-embeddings-api-and-media-pipeline.md) or activation of
[ADR-060](060-embeddings-durable-workflow-foundation.md). ADR-123 remains a
proposal. This decision does not authorize historical receipt mutation,
automatic reindexing, or new shared-original permissions.

## Follow-up

Gate rollout on SQLite and native PostgreSQL parity, crash and race tests,
cold deployment checks without Redis, real persistent Chroma and live CDP
retrieval with a lexical negative control. Test restored proof without
provider work separately from confirmed loss followed by a paid rebuild.
See the design for command
variants, limits, proof format, rollback rules and the review checklist.
