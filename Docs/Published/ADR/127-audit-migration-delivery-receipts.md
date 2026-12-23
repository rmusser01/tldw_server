# ADR-127: Remember delivered audit event IDs across migration replays

**Status:** Proposed
**Date:** 2026-12-02
**Backfilled from:** Not backfilled
**Decision owner:** Audit subsystem maintainers, pending review
**Related task:** [TASK-15721.1649](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-15721.1649%20-%20Migrate-late-arriving-audit-events-independently-of-their-event-timestamps.md)

## Decision

The shared audit database keeps one receipt per delivered event ID across all sources. The receipt contains only the SHA-256 fingerprint of that ID. Each migration chunk commits its receipts, newly inserted events, changes to daily statistics and source checkpoint together.

## Context

An event can arrive after the migration has passed its timestamp. SQLite rowids can also be reused after pruning or rebuilding a source file. A stored cursor helps find the next batch, but either change can place an unseen event before the cursor. The shared database can retire event rows while an old source or its backup still contains them.

## Replay and upgrade

Read the source in rowid order. On resume, scan the prefix through the checkpoint in bounded batches, projecting rowids and event IDs for rows that carry an ID. Reconcile unfamiliar identities even when they occupy an old rowid. Event time still determines the appropriate daily aggregate. An existing receipt skips delivery. An event already present in the shared database can acquire a receipt without incrementing its aggregate again.

A legacy checkpoint that names an event vouches for that event ID alone. A timestamp-only or rowid-only checkpoint leaves the prefix unproven. Replay it against shared event IDs and receipts. Where an older migration already retired a destination event, only surviving identity evidence can establish delivery. An unproven source row may therefore be imported again on upgrade.

For a source row without an event ID, derive a stable ID from the source path, the typed contents of the row and the occurrence number among identical observations. This requires reading those rows' contents and preserves multiplicity when physical rowids change. Moving an ID-less source to a new path changes that identity. Earlier randomly assigned IDs cannot reliably be linked back to these observations.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Resume solely from an event timestamp or the last rowid | Late arrivals and reused rowids can hide an unprocessed event. |
| Deduplicate solely against live destination events | Replaying an old source could restore a retired event and add its statistics again. |
| Mark individual source rows as delivered | This requires modifying legacy databases and cannot cover a separate replayable copy. |

## Consequences

The receipt index grows by one fingerprint per distinct delivered ID. The migration leaves source files unchanged. Operators should back up and restore receipts with the shared database and retain them for as long as any source or backup can replay those events. Clearing receipts while old sources remain replayable can restore retired events and affect daily totals. Decommission replayable copies before discarding the corresponding delivery history.
