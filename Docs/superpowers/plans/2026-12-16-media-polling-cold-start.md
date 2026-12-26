# Media ingestion polling and PostgreSQL cold startup

TASK-16520.9.5 and TASK-16520.9.6 follow the 2.3 s main-thread sample in TASK-16520.9.2.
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

## Stage 3. PostgreSQL worker test synchronization (TASK-16520.9.7)

**Goal** Avoid duplicate migration work and synchronous observer queries during the scope test.
**Success criteria** Keep the restricted fixture, real Jobs operations, both owners, sentinel
row and existing five-second deadline for both termination paths with and without the outbox.
**Tests** Run the complete PostgreSQL media scope suite, including all four worker scenarios.
**Status** Complete. All four worker cases timed out initially. The observer repeatedly
opened two connections while the worker repeated schema setup. A trace measured 4.854 s
in that second setup alone. Reuse the fixture's initialized PostgreSQL manager and wait
for the real settlement callback, then verify each stored outcome as its owner. All 13
scope tests and the six polling regressions passed together in 158.64 s. The six also
ran in stage 2, for 299 distinct passing tests. Ruff and changed-section formatting
passed. Bandit reported the same three existing pytest assertion findings in the
unrelated recovery test and no new findings.

## Stage 4. Verify PostgreSQL cold startup

**Goal** Repeat the FastAPI lifespan against fresh AuthNZ and restricted content databases.
**Success criteria** Verify the policy target, successful first LLM rollup, media polling threads
and shutdown with unchanged timeout and pool settings. Record any remaining long pauses.
**Tests** Trace live calls and measure the interval between 50 ms event-loop heartbeats.
**Status** Complete. Both runs used the repository PostgreSQL fixtures, a restricted
content role, multi-user AuthNZ and the default SQLite Jobs store. The existing
`DISABLE_HEAVY_STARTUP=1` profile was unchanged. The live AuthNZ pool matched the
configured defaults of 5 minimum and 20 maximum. No timeout or polling interval changed.

| Observation | Baseline | After 320354fb59b |
| --- | ---: | ---: |
| Media polls on the event-loop thread | 104 of 104 | 0 of 99 |
| Slowest observed media poll | 1.812 s | 0.184 s |
| First LLM rollup | 0.241 s | 0.547 s |
| Content policy installation and checks | 44.011 s | 44.330 s |
| Startup, shutdown and fixture cleanup | Passed | Passed |

The fixed worker ran 33 default-queue and 66 low-queue polls. All three worker
initializations also ran off the main thread. The after run verified the policy target,
recorded no media poll errors or media-worker stall samples and exited successfully.
Host load varied, so poll durations are descriptive only.

In a separate controlled check, adding a 2.3 s delay to a real SQLite queue poll
held that worker for 2.3284 s. The event loop still ran 44 heartbeats during the
poll. The largest interval was 63.2 ms with a 50 ms heartbeat.

The longest interval in the after run was 3.620 s during initial content database and
webhook setup before the workers started. A later 1.549 s interval had no identifiable
application frame in the watchdog sample. Neither interval was attributed to media polling.
