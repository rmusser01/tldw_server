# ADR-300: Commit WebSub push deliveries before acknowledgement

**Status:** Proposed
**Date:** 2026-12-11
**Backfilled from:** not backfilled
**Decision owner:** Watchlists maintainers, pending review
**Related task:** TASK-15721.1502 and TASK-15721.1503
**Related spec/plan:** [Watchlists API](../API-related/Watchlists_API.md#websub-push-delivery)

## Decision

A WebSub hub receives an empty HTTP 200 only after one transaction on the owner's Media backend commits all accepted feed items, their deduplication keys and the completion timestamp.

## Context

The old callback acknowledged before starting a process-local task. A restart could discard the payload, and a failed item could advance the delivery timestamp. The existing Collections and Watchlists stores can share a single SQLite or PostgreSQL transaction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Schedule an in-memory task | A successful response would still leave work that cannot survive a restart. |
| Queue the entire message durably | A second durable payload store, retention policy and recovery worker would add complexity for a bounded operation on one backend. |

## Consequences

- Authenticate while reading bounded chunks and parse with defusedxml outside the event loop. Reject excess bytes or entries without publishing a partial feed.
- Record valid receipt separately. A failed batch leaves that receipt visible and invites a hub retry with HTTP 503. Receipt and completion never postpone subscription verification retries.
- Recheck the subscription generation and active state while holding the database writer lock. Replayed entries are skipped using an owner-scoped `feed_websub_delivery_items` receipt written in the same transaction as their content. Pushes never write the scheduled poll's seen keys, so a later poll still ingests the entry. On PostgreSQL the receipt table forces row-level security by owner.
- A hub waits for storage and may retry if the response is lost. No accepted delivery needs a background worker. An uncommitted delivery depends on the hub retrying after a failure.
