# ADR-118 — Recover asynchronous file exports across Collections, Jobs and storage

**Status:** Proposed

**Date:** 2026-11-30

**Backfilled from:** not backfilled

**Decision owner:** Files and Collections maintainers

**Related task:** TASK-15721.1321 and TASK-15721.1322

**Related spec/plan:** [Files export operations and recovery](https://github.com/rmusser01/tldw_server/blob/dev/Docs/Operations/File_Artifacts_Exports_Runbook.md)

## Context

An asynchronous Files request writes to independent Collections, Jobs and AuthNZ databases and to two existing file stores. Each database may commit before its caller receives an acknowledgement. A worker can also finish while the producer is still returning the accepted response.

## Decision

Collections commits the pending artifact and a server-generated UUID in one transaction. An optional owner-scoped HTTP idempotency key identifies repeated submissions with the same request body. A different valid asynchronous body or a removed artifact returns HTTP 409 on key reuse. A request without a key creates a new artifact. Jobs uses the UUID for its existing idempotent admission and remains authoritative for attempts, backoff and failure. The producer can attach the numeric Jobs ID after the worker finishes. The worker also reconciles outstanding admissions on startup and every 30 seconds.

The same UUID identifies the managed generated file in AuthNZ. Its existing quota-owner lock serializes the registration and byte charge. A retry uses those registered bytes, including when an earlier renderer produced different bytes. Collections publishes the one-time download under the pending artifact's generation and records completion in the same transaction. A replay after download or expiry leaves that completion intact.

An interrupted write may leave a complete file or a staging file at its reserved path. A retry replaces that exact path. When an unpublished job ends or its artifact is removed, the worker reconciles the two files and refunds its registration. Operational storage failures leave that work eligible for another sweep. An eligible admin retry may reopen an unpublished artifact after Jobs issues a new lease. Previously queued files can be adopted when the live owner and numeric job receipt match.

PostgreSQL forces the established Collections owner policy on reads and writes. Ordinary serving roles use the authenticated content scope. For cross-owner recovery an explicitly granted, no-argument database function returns only unsettled owner IDs, including hard-deleted artifacts awaiting cleanup. Its schema owner and fixed query, search path and function-local settings constrain discovery. The worker uses a separate owner scope for each subsequent operation.

## Alternatives considered

Jobs idempotency by itself leaves an accepted Job without a recoverable file request. A transaction spanning rendering would hold database locks across provider execution. Giving the worker unrestricted access to ledger payloads would exceed the access it needs to find pending owners.

## Consequences

A renderer can run more than once before any bytes are registered. Separate transactional stores and filesystem writes give eventual recovery. An asynchronous worker and its configured filesystem must be available for that recovery. Once publication succeeds, the managed file follows its own retention policy and the separate one-time download keeps its established lifetime.

An attached receipt records the completed or retired generation for download replay and administrative retry throughout the artifact’s lifetime. The worker discards settled, detached receipts for unkeyed artifacts. Explicit caller keys retain their conflict semantics after removal.

[ADR-020](020-db-management-per-user-paths-and-content-backend.md) governs database path resolution and shared content backend selection. Files retains its existing owner output and temporary-download directories and the storage service retains its generated-file policy. [ADR-058](058-jobs-completion-row-identity.md) governs Jobs identity. [ADR-094](094-jobs-resource-admission-and-domain-publication.md) governs domain-owned publication.

## Follow-up

Verify serving grants and exercise the one-time download after rollout as described in the Files runbook.
