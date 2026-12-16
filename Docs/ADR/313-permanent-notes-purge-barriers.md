# ADR-313 — Preserve a permanent Notes identity barrier across replica restores

**Status:** Proposed
**Date:** 2026-12-01
**Backfilled from:** Not backfilled
**Decision owner:** tldw_server and Chatbook Notes/Sync maintainers
**Related task:** Server TASK-15920, TASK-15931 and Chatbook TASK-1602.6
**Related spec:** [Notes purge protocol v1](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Design/2026-12-01-notes-purge-v1.md)

## Decision

Give explicitly confirmed permanent Notes deletion a separate negotiated capability. Record a content-free, owner-scoped barrier for each selected Notes identity and retain its authority across compaction, re-enrollment and backup rollback.

The requester selected a separately provisioned deletion ledger outside normal home-server backups. Its private directory, independently held ledger identity and MAC key are deployment trust inputs. Record content-free identity barriers in that ledger. Keep a verified prefix stamp with each installed home projection. A restored home must replay the external suffix before admitting Notes. If the ledger is unavailable, damaged, divergent or older than the home stamp, pause Notes sync until an operator recovers the trusted ledger and reconciles the home. Never initialize a fresh ledger during recovery.

Once the home has erased a published Note, a returning device may already have consumed a journal position higher than every surviving Notes envelope. During erasure the home preserves the accepted, nonsuperseded `notes.note:v1` server sequence on the existing owner-, dataset- and generation-scoped deletion barrier. An authenticated device can request the highest verified retired position in its own dataset with `include_retired_cursor=true` on first-link inventory or capture. The ordinary frontier continues to name a live envelope that a new device can fetch. A returning device may use the separate retired position to check a cursor it already delivered. The home withholds this value when its retirement evidence or journal allocator cannot verify it. Old retirement receipts without a server sequence retain their replay protection and supply no cursor certificate. Replaying a verified deletion against a restored journal can record the original sequence. [Retired cursor verification](https://github.com/rmusser01/tldw_server/blob/dev/tldw_Server_API/tests/e2e/test_notes_purge_authority.py)

## Context

Trash and restore are reversible under ADR-031. Historical envelopes can reconstruct a note after its product row disappears. A peer may own an unpublished edit or return with an old database. Neither possession of matching text nor a shared attachment digest proves that two objects have the same owner. The requester approved one scoped cross-device confirmation and propagation to enrolled replicas in Chatbook ADR-367. Server support is proposed.

## Alternatives considered

| Approach | Consequence |
| --- | --- |
| Reuse Notes tombstones or retention compaction | Restore can legitimately reverse a tombstone. Compaction waits on delivery and may remove information an old peer needs. Neither operation blocks resurrection across backup rollback. |
| Extend Personal Context's profile purge | Its custody, generation, scope and verified cleanup claim cover an entire Personal Context profile. Notes needs individual identity barriers and owner-aware dependency cleanup. |
| Store the only fence alongside the note database | Restoring a pre-purge server backup would restore both the data and its authority to serve it. |

## Consequences

Acceptance requires durable independent recovery evidence, an admission fence shared with writers and read publication, replayable cleanup, and restore-before-access enforcement. Peers that cannot attest to cleanup remain individually visible in status. Shared bytes remain accessible through live independent references. Physical backup expiry is a deployment property.

The storage primitive verifies records, returns bounded recovery pages and serializes append/retry. It cannot detect simultaneous restoration of both stores to a compatible, valid old prefix using only those stores. A separately held newer witness or independently verified current ledger copy is required after a suspected rollback of the entire host. The placement decision does not entail deployment of a second authority on a separate machine.

## Follow-up

Qualify the full protocol on two actual Notes owners and the home server before advertising the capability. Continue to use the existing Notes tombstone contract for Trash. [ADR-031](031-notes-capability-sync-domains.md) · [ADR-034](034-durable-server-origin-sync-mutation-batches.md) · [ADR-037](037-canonical-notes-link-sync-and-derived-graph-projections.md) · [ADR-039](039-canonical-notes-task-sync-and-derived-checklist-projections.md) · [ADR-040](040-synchronized-moodboards-and-studio-authority.md) · [ADR-048](048-sync-blob-upload-expiry-as-a-read-time-predicate.md)
