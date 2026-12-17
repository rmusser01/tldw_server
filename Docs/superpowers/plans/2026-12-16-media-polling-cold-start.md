# Media ingestion polling and PostgreSQL cold startup

TASK-16500.5 and TASK-16500.6 follow the 2.3 s main-thread sample in TASK-16500.2.
Keep the existing Jobs lease, retry, and shutdown contracts. No new ADR is needed.
[ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md) governs lifespan
ownership and [ADR-058](../../ADR/058-jobs-completion-row-identity.md) preserves
job identity. [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md)
continues to govern the content database during the startup check.

## Stage 1. Reproduce the blocked poll

**Goal** Measure media queue operations separately from event-loop scheduling delays.
**Success criteria** Identify where the synchronous work runs and capture a failing regression.
**Tests** Hold a real worker's acquisition at a barrier and compare loop and acquisition threads.
**Status** Complete. All six regression cases failed on the main-thread acquisition.
A low-queue poll occupied 1.812 s of a 1.866 s heartbeat interval on the baseline startup.

## Stage 2. Keep polling responsive

**Goal** Move blocking media Jobs work off the event loop while retaining one claim per worker.
**Success criteria** Preserve dispatcher scope, drain a started claim on a cooperative stop,
and release an unhandled claim on task cancellation using its original lease.
**Tests** Regular and heavy ingestion, cancellation, Jobs WorkerSDK, disposition and shutdown suites.
**Status** Complete. Media worker setup and each synchronous poll run on an owned thread.
The single claim loop propagates the media-only dispatcher scope. A cancelled claim is
released only with the original worker and lease identifiers. Other workers retain their
existing execution model. All 286 tests passed with default deadlines, including the six
new barrier cases. Ruff, changed-section formatting, Bandit and whitespace checks passed.

## Stage 3. PostgreSQL worker test synchronization (TASK-16500.7)

**Goal** Avoid duplicate migration work and synchronous observer queries during the scope test.
**Success criteria** Keep the restricted fixture, real Jobs operations, both owners, sentinel
row and existing five-second deadline for both termination paths with and without the outbox.
**Tests** Run the complete PostgreSQL media scope suite, including all four worker scenarios.
**Status** In progress. The previous observer repeatedly opened two connections while the
worker repeated schema setup. A trace measured 4.854 s in that second setup alone.

## Stage 4. Verify PostgreSQL cold startup

**Goal** Repeat the FastAPI lifespan against fresh AuthNZ and restricted content databases.
**Success criteria** Verify the policy target, successful first LLM rollup, media polling threads
and shutdown with unchanged timeout and pool settings. Record any remaining long pauses.
**Tests** Trace live calls and measure the interval between 50 ms event-loop heartbeats.
**Status** In progress. The baseline ran all 104 polls on the event-loop thread. The
original configuration uses PostgreSQL for AuthNZ and content and SQLite for Jobs.
