# RPG startup responsiveness on PostgreSQL

The baseline on 3d2ad783529 uses two disposable PostgreSQL fixtures, default
pool sizes and deadlines, SQLite Jobs and the established light startup profile.
App import took 23.16 s and lifespan entry to readiness took 14.86 s. Compare
runs on this machine with care because host load changes. A 50 ms heartbeat
measures responsiveness while each startup operation is in flight.

**ADR check** No new ADR required. [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs content database selection. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md)
governs startup, cancellation and teardown. Keep the same lifecycle owners,
policy checks and readiness gates. No new storage or persisted cache.

## Stage 1. Worker polling · TASK-16520.11

**Goal** Move synchronous acquisition for the five observed workers onto the
existing WorkerSDK owned polling path. Sharing and both study workers occupied
a 980 ms interval. TTS and Audio Studio occupied a second 957 ms interval.
**Success criteria** Preserve filtering, database scope and late-claim handling.
**Tests** Block acquisitions and check thread, cancellation and lease ownership.
**Status** Complete. Five new blocked-poll cases failed on the synchronous
entry points and passed with offload_acquire. All 95 worker checks passed.
The tests cover the database thread, Audio Studio context propagation and
return of a lease obtained after cancellation.

## Stage 2. Catalogs and module imports · TASK-16520.12

**Goal** Address the 382 ms interval spanning routing, authentication and
privilege metadata, and 269 ms during MCP module import.
**Success criteria** Validate in order, drain work on cancellation, register
modules on the application loop and retain existing error handling.
**Tests** Barrier tests and lifecycle, privilege and MCP regressions.
**Status** Complete. Route-map audit, metadata validation, catalog reads and
approved MCP imports now run in owned workers. All three scheduling checks
failed on the original implementation. The 53-case suite passed after the
changes. Startup still awaits each prerequisite before progressing.

## Stage 3. OpenAPI readiness · TASK-16520.13

**Goal** Reduce the serial cost of the full schema build (9.10 s here).
**Success criteria** Serve the identical schema before admission, preserve
errors and avoid adding a cache invalidation or cross-process dependency.
**Tests** Compare the whole document, observe progress of independent work
and verify rollback and cache reuse. Measure contention before selecting overlap.
**Status** Pending.

## Stage 4. Cold verification · TASK-16520.14

**Goal** Aim below 250 ms per heartbeat interval and 20 s lifespan to ready.
**Success criteria** Record all runs, residual stalls, database policy checks,
rollup, off-loop polls and cleanup, and verify the published PR head.
**Tests** Fresh interpreter and PostgreSQL fixtures with default deadlines.
**Status** Pending.
