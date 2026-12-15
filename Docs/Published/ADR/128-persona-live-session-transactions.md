# ADR-128: Serialize Persona Live session transitions in the owner’s database

**Status:** Proposed
**Date:** 2026-12-02
**Backfilled from:** Not backfilled
**Decision owner:** Repository owner (@rmusser01), pending review
**Related tasks:** TASK-15721.3350 and TASK-15721.3351
**Related decisions:** [ADR-046](046-persona-live-conversation-and-voice-runtime.md), [ADR-080](080-chacha-postgres-checkouts-owned-by-entry-points.md), [ADR-091](091-bounded-durable-persona-session-transcripts.md)

## Decision

Create, resume, focus, stop and streaming preference updates read and update the owner’s Persona session state in one ChaCha transaction. SQLite reserves its writer before the first read. PostgreSQL takes a transaction-scoped advisory lock derived from the owner ID in a Persona Live namespace. One owner can focus at most one active session across all personas and surfaces.

Store each active create claim in the session’s existing private preferences as a SHA-256 digest of its normalized original surface and key. The enclosing row supplies the owner and persona. Adopt a legacy scalar key when updating a session and preserve its original surface when a regular resume moves that session. A compatible resume can bind another key. Stopping the session releases every bound key. Local runtime activation and stop notifications follow a successful database commit.

## Context

The previous process-local lock allowed two workers to commit separate sessions for the same retry. Partial focus changes, stale streaming preference writes and stopping the winner of an old incomplete transition could expose a second focus. Older clients also depend on a stopped session’s key being available for a new session.

## Alternatives considered

A separate indexed claims table could shorten lookup time. It would require migrations and a second lifecycle for the same session data. Per-row optimistic retries remain valuable for preference updates but cannot protect an absent claim or make updates to several focus rows atomic.

## Consequences

Workers serialize decisions for the same owner. SQLite shares its existing single-writer limit across the database. Keyed creates scan that owner’s sessions for the selected persona. An active session’s private bindings grow with the number of distinct keys used to resume it, and stop removes them together. Reads of committed state and existing public response formats remain compatible.
