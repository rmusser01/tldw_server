# Database validation and webhook startup responsiveness

TASK-16520.9.8 and TASK-16520.9.9 follow the 3.620 s interval measured in TASK-16520.9.6.
No new ADR is needed. [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs backend selection. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md)
keeps startup ordering, ownership and rollback in Services. Both decisions remain in effect.

## Stage 1. Locate blocking calls

**Goal** Time content validation, claims preflight and Evaluations manager initialization
separately during the FastAPI lifespan.
**Success criteria** Identify the executing threads and reproduce a blocked event loop.
**Tests** Measure 50 ms heartbeats and hold each database operation behind a test barrier.
**Status** Complete. In the baseline, 2.578 s of content validation, 8 ms of claims
preflight, 29 ms of Evaluations pool initialization and 29 ms of webhook setup all ran
on the main thread. The four new scheduling and rollback cases failed as expected.

## Stage 2. Keep the event loop responsive

**Goal** Run blocking initialization on owned worker threads in the current startup order.
**Success criteria** Startup still waits for validation and warmup. A failure stops the
sequence, and cancellation waits for the worker before rolling back acquired resources.
**Tests** Exercise ordering, cancellation, test mode, disabled routes, failures and shutdown.
**Status** Complete. Both blocking calls now use `asyncio.to_thread` with
`await_owned_worker`. Passing the current context to the worker keeps the rollback
registrations attached to the right lifespan. Claims preflight still runs between
the two calls. All 58 focused tests passed, including all five new cases.
All 18 integration tests passed, covering lifespan rollback, both startup
delegation paths and PostgreSQL usage aggregation. Ruff checks and formatting
passed. Bandit found no issues in the changed Python files.

In separate controlled checks, a simulated 3.62 s wait in content validation allowed
68 heartbeats with a maximum interval of 88.5 ms. The same wait in webhook setup
allowed 67 heartbeats with a maximum interval of 72.6 ms. The target was 50 ms.

## Stage 3. Verify PostgreSQL cold startup

**Goal** Repeat the TASK-16520.9.6 profile using fresh AuthNZ and restricted content fixtures.
**Success criteria** Confirm setup timing, PostgreSQL policy target, pool bounds, first
usage rollup, media polling, startup, shutdown and cleanup without altering any deadlines.
**Tests** Compare live phase timings and heartbeat gaps, including any remaining delays.
**Status** Complete. Each FastAPI lifespan used fresh multi-user PostgreSQL AuthNZ
and restricted PostgreSQL content fixtures, the default SQLite Jobs store and the
existing `DISABLE_HEAVY_STARTUP=1` profile. The live AuthNZ pool matched the default
minimum of 5 and maximum of 20. No timeout or pool size was overridden.

| Observation | Before (65692858e0e) | After (f37fbcb8fd4) |
| --- | ---: | ---: |
| Thread running validation and both manager constructors | Main | Worker |
| Time from validation entry through webhook return | 2.647 s | 1.650 s |
| Event-loop heartbeats in that window, 50 ms target | 0 | 32 |
| Longest interval within that window | 2.647 s | 53.54 ms |
| First LLM usage rollup | 0.368 s | 0.929 s |
| Subsequent PostgreSQL policy installation and checks | 25.832 s | 78.025 s |
| Main-thread media polls | 0 of 97 | 0 of 315 |
| Startup, shutdown and fixture cleanup | Passed | Passed |

Both runs verified the policy target and exited successfully. The heartbeat
calculation includes the intervals from phase entry to the first tick and from
the last tick to phase exit. No ticks occurred inside the original setup window.
The fixed validation took 1.611 s and all 32 ticks occurred during that work.
Host load varied. These timings measure responsiveness during setup and do not
establish an overall startup speedup.

Later in the fixed run, a 1.806 s interval included chunk-template initialization
and worker registration. The two longest intervals, 7.724 s and 6.472 s, were
after policy setup and before readiness. The watchdog did not capture an application
frame for either. Both were outside the database and webhook initialization window.
