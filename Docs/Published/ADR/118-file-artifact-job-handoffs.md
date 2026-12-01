# ADR-118 — Recover asynchronous file exports across Collections, Jobs and storage

**Status** — Proposed

**Date** — 2026-11-30

**Related tasks** — TASK-15721.1321 and TASK-15721.1322

## Context

An asynchronous Files request writes to independent Collections, Jobs and AuthNZ databases and to two existing file stores. Each database may commit before its caller receives an acknowledgement. A worker can also finish while the producer is still returning the accepted response.

## Decision

Collections commits the pending artifact and a server-generated UUID in one transaction. An optional owner-scoped HTTP idempotency key identifies repeated submissions with the same request body. Jobs uses the UUID for its existing idempotent admission and remains authoritative for attempts, backoff and failure. The producer can attach the numeric Jobs ID after the worker finishes. The worker also reconciles outstanding admissions on startup and every 30 seconds.

The same UUID identifies the managed generated file in AuthNZ. Its existing quota-owner lock serializes the registration and byte charge. A retry uses those registered bytes, including when an earlier renderer produced different bytes. Collections publishes the one-time download under the pending artifact's generation and records completion in the same transaction. A replay after download or expiry leaves that completion intact.

An interrupted write may leave a complete file or a staging file at its reserved path. A retry replaces that exact path. When an unpublished job ends or its artifact is removed, the worker reconciles the two files and refunds its registration. Operational storage failures leave that work eligible for another sweep. An eligible admin retry may reopen an unpublished artifact after Jobs issues a new lease. Previously queued files can be adopted when the live owner and numeric job receipt match.

## Consequences

A renderer can run more than once before any bytes are registered. Separate transactional stores and filesystem writes give eventual recovery. An asynchronous worker and its configured filesystem must be available for that recovery. Once publication succeeds, the managed file follows its own retention policy and the separate one-time download keeps its established lifetime.

This applies ADR-020 to physical storage, ADR-058 to Jobs identity and ADR-094 to domain-owned publication. Using only Jobs idempotency would leave an accepted job without a recoverable file request. Holding a transaction open in a renderer would extend database locks across provider execution.
