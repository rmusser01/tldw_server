# ADR-130 Ingestion source attempts and sink recovery

**Status** Proposed

**Date** 2026-12-03

**Related task** TASK-15721.2130

## Context

The Jobs queue, source catalog, Notes, Media and canonical Notes Sync can each
use a different database. A source may take longer than its original lease to
scan. A process can die after changing a product, after updating the source's
publication head, or before acknowledging the queue.

## Decision

Renew the delivery's exact lease while the worker runs. Persist its Jobs UUID
and lease in the source catalog. Use the source state row to serialize catalog
publication and check the enrolled delivery again after extraction. Preserve
the independent extraction and snapshot ordering of archive uploads. A new
delivery can take over the same job. A different job can reclaim a reservation
whose queue receipt is missing, terminal or expired. Recheck the queue receipt
with the source row locked. The dispatcher uses Jobs authority for its domain
and each handler uses the persisted owner's Jobs and content scope.

Order each sink mutation and the final catalog commit against cancellation
and replacement by locking the live Jobs row and checking the database clock.
SQLite uses a writer reservation. PostgreSQL locks the job row. Keep scanning
and user file extraction outside the Jobs lock. Run blocking acquisitions off
the event loop so another source can finish its commit.

In the product transaction, persist the resulting binding and version with
the last mutation for that owner, source and path. Apply all unacknowledged
product receipts to the catalog before computing the next diff. Commit their
acknowledgements, item events, snapshot, publication head and terminal job
result together. On redelivery, return the stored result to Jobs. Archive
retention reads the committed head before removing obsolete raw files.

Canonical Notes Sync commits independently of the Notes product database.
Persist the exact pending request and its dataset before sending it. A
successor checks the existing Sync batch manifest. A committed request can
finish projection using its original idempotency key. Discard an unexecuted
intent and let the current source diff decide whether the change is still
wanted. Completed product receipts contain binding metadata and hashes.

## Consequences

A crash after one product write can leave a visible note or media item before
the catalog catches up. Recovery requires a running worker and the affected
stores. Jobs cancellation serializes with a bounded commit already admitted.
A cancellation between two items prevents the next write. The compact terminal
catalog result can outlive Jobs retention. Each product keeps one handoff per
source path, including absent paths.

Product bootstrap adds the receipt table on current databases without consuming
a Notes or Media schema version. PostgreSQL schema owners must install the
owner-scoped table before least-privilege runtime workers start. Upgrade all
workers together so every publisher participates in the source fence.

## Alternatives

A Jobs completion token alone cannot protect a product write made earlier.
A catalog-only receipt cannot distinguish an unacknowledged product commit
from an unexecuted mutation. A distributed transaction would require a commit
protocol spanning SQLite, PostgreSQL and the canonical Sync service.

[ADR-094](094-jobs-resource-admission-and-domain-publication.md) governs Jobs
admission and domain publication. [ADR-129](129-archive-upload-snapshot-publication.md)
governs archive identity, enqueue recovery and publication order.
