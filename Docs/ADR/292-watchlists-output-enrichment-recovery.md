# ADR-292 Recover Watchlists output enrichment from the saved output

**Status** Proposed
**Date** 2026-12-11
**Related task** TASK-15721.1128

## Context

Creating a briefing exposes its rendered file before optional grouping and summaries finish. The Scheduler and the owner’s Collections database can commit independently. A process can stop after either write. Watchlists scraped item IDs and Collections content item IDs come from different tables in the same Media database.

## Decision

Store the enrichment configuration, selected Watchlists item IDs and pending status together on the primary output. Use the existing Scheduler handler and its owner/output idempotency key for both initial admission and recovery. A lifecycle worker scans on startup and once per minute. It opens SQLite catalogs read-only and uses the authenticated owner scope on PostgreSQL. The worker patches terminal status and phase fields under the output row lock. Delivery updates patch their own fields under the same lock.

A partial index on the owner and output ID contains live pending primary requests. SQLite guards native JSON extraction with `json_valid`. PostgreSQL uses an immutable predicate that handles malformed historical JSON text. Normal Collections schema initialization installs the index. Recovery inspects one bounded page per owner per sweep in older catalogs and opens the owning Collections store for upgrade after locating a pending request. Legacy scan positions live for the recovery worker’s lifetime. A new process resumes legacy discovery at the beginning of each unindexed store. A PostgreSQL runtime role awaiting an owner migration can dispatch eligible legacy pages and revisit them on later sweeps.

The consumer reads selected rows from the owner’s Watchlists store in pages of 500 distinct IDs. Grouping and briefing generation share the resulting ordered data. Re-delivery after a durable completion reuses the saved outcome. A provider can receive a repeated call if an attempt stopped between its reply and the local terminal commit.

## Consequences

The primary output remains readable while Scheduler is unavailable. A healthy recovery pass can resubmit lost work and can transfer exhausted Scheduler evidence to a still-pending output. The partial index removes an output when its status or deletion state changes. Building the index inspects existing output metadata once per physical catalog. In an indexed catalog an empty owner lookup is an index seek, and each subsequent page reads at most 100 pending IDs. PostgreSQL schema owners perform the index migration using the existing Collections bootstrap process.
