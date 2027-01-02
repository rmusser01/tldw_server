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
**Status** Evaluated two alternative schedules in disposable processes.
Keep the current off-loop generation and the app's own in-memory cache.

* Overlapping schema generation with the beginning of lifespan increased the
  content database check from 0.41 s to 10.91 s. The check finished just
  after schema generation. The longest heartbeat interval was 467 ms.
* Warming the schema just before the worker group started delayed the first
  rollup until after the 11.69 s build. The subsequent run using the existing
  order reached readiness in 12.90 s, versus 18.15 s for the experiment.
  Host load varied, so neither comparison establishes a fixed speedup.
* Retain the existing readiness gate. The full document depends on registered
  routes, application metadata and model definitions. Reusing a document across
  processes would require invalidation whenever those inputs change.

An isolated profiler counted 3,498 distinct models and 3,589 repeat calls to
FastAPI's model-field discovery during a single generation. The repeats took
2.53 of the builder thread's 9.21 CPU seconds. This is a cost estimate. It
doesn't establish how much a cache would save. A per-build cache in FastAPI
would be worth measuring upstream. Avoid replacing a process-wide FastAPI
function to optimize one application.

## Stage 4. Cold verification · TASK-16520.14

**Goal** Aim below 250 ms per heartbeat interval and 20 s lifespan to ready.
**Success criteria** Record all runs, residual stalls, database policy checks,
rollup, off-loop polls and cleanup, and verify the published PR head.
**Tests** Fresh interpreter and PostgreSQL fixtures with default deadlines.
**Status** Complete. All four runs in the retained configuration
met the heartbeat target. Three reached readiness within 20 s of lifespan
entry. Import time alone can exceed 20 s.

### Method

Use the test suite's two isolated PostgreSQL fixtures in multi-user mode.
Keep a separate restricted content role, SQLite Jobs, the default AuthNZ
pool of 5–20 and 60 s command timeout. Set `DISABLE_HEAVY_STARTUP=1` as in the
earlier RPG profile. These timings exclude optional heavy initialization.

Time module import separately. At lifespan entry start a 50 ms asyncio
heartbeat. Measure readiness at the first lifespan yield, check the real
policy initializer ran on the content database and observe the usage rollup.
Check both media queues and record the largest heartbeat interval through
one second after admission. Exit lifespan and compare the full schema using
SHA-256 of `json.dumps(document, sort_keys=True).encode()`. Tear down both
databases after the application process exits.

### Results

Times are in seconds except for the longest heartbeat interval and the
rollup duration, which are in milliseconds. OpenAPI runs within lifespan.
Total measures the trace start through the first yield, including import.

| Run | Import | Lifespan | Total | OpenAPI | Max gap (ms) | Rollup (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 23.16 | 14.86 | 38.03 | 9.10 | 980 | 94 |
| Experiment, concurrent with database setup | 26.45 | 17.54 | 44.01 | 11.08 | 467 | 107 |
| Retained order 1 | 31.88 | 28.65 | 60.55 | 18.47 | 193 | 222 |
| Experiment, before workers | 24.22 | 18.15 | 42.38 | 11.69 | 160 | 182 |
| Retained order 2 | 24.76 | 12.90 | 37.67 | 8.04 | 160 | 77 |
| Diagnostic, model-field profiling | 22.55 | 16.21 | 38.77 | 9.81 | 170 | 111 |
| Retained order 3 | 19.40 | 14.30 | 33.71 | 8.49 | 139 | 103 |
| Retained order 4 | 21.62 | 17.55 | 39.18 | 10.51 | 184 | 114 |

Across the four retained runs the median maximum interval was 172 ms.
Median time to readiness from lifespan entry was 15.92 s and median total
time was 38.43 s. The scheduling change improved responsiveness. These
measurements do not establish a reduction in total cold-start time.

All 66 observed acquisitions across the five changed workers ran off the main
thread in those four runs. The 82 media polls also stayed off the main thread.
Each run completed database policy setup, the rollup and normal shutdown.
Both fixtures closed after every run. The schema was available and reused
at admission, with 2,376 paths, 3,601 component schemas and the same digest
in all eight processes.

`839a1e36605d0a9fbe785518255c7b6c648ae20c041b418979aefe95d00dd17d`

### Regression checks

The combined worker, MCP, catalog, lifecycle, startup rollback and schema
suite passed all 301 cases with default timeouts in 124.78 s. Ruff checks
passed on the changed Python files. Bandit reported 221 findings on both
the original and updated scope, with no additions by file and rule.
