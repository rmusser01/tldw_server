# Startup pause investigation and PostgreSQL verification

TASK-16520.9.10 through TASK-16520.9.13 follow the three event-loop intervals
measured in TASK-16520.9.9. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md)
governs readiness, ordering and teardown. [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs the content database. No change to these rules is planned.

## Stage 1. Attribute both late intervals

**Goal** Distinguish the 7.724 s and 6.472 s observations using a new cold trace.
**Success criteria** Separate event-loop work from pauses affecting all Python threads.
**Tests** Time schema phases, garbage collection, loop heartbeats and a second thread.
**Status** Complete. The historical trace recorded only the event-loop gaps. A
new trace reproduced two process-wide stops in schema warmup. The first diagnostic
run captured collections of 519 and 702 ms, then its stack sampler hung during
cleanup. The isolated tracer was terminated and its parent closed both fixtures.
The repeat used collector callbacks, phase timings and a second Python thread.

| OpenAPI operation | Full collection | Loop interval | Monitor interval |
| --- | ---: | ---: | ---: |
| Pydantic type adapter construction in get_definitions | 903 ms | 964 ms | 969 ms |
| FastAPI jsonable_encoder after model dump | 888 ms | 896 ms | 890 ms |

The collector ran on the schema thread in both cases. Full collections stop other
Python threads, including the watchdog, which explains the missing application
frames. The original 7.724 s and 6.472 s samples are consistent with this mechanism.
The historical trace lacks collector events, so exact attribution remains uncertain.

## Stage 2. Fix the late pauses

**Goal** Remove the measured causes while retaining schema behavior and readiness.
**Success criteria** Prove cache, errors, cancellation and schema compatibility.
**Tests** Targeted schema tests, full document comparison and a cold trace.
**Status** Complete. The schema and lifecycle suites passed all 166 cases with
default timeouts. They include the seven new scope cases and the four corrected
rollback checks. The fresh deployment measurement follows in Stage 4.

The normal full application now temporarily excludes objects already present at
the beginning of schema generation from cyclic collection with CPython's
`gc.freeze()`. This is process-wide. New objects remain collectible while the
builder runs. A lock serializes full builds and a `finally` block returns the
existing objects to the oldest generation before startup can finish or unwind.
The ordinary worker still handles custom builders and minimal apps. The guard
skips disabled collectors, externally frozen heaps and restricted inspection.
CPython 3.12 can permanently track immortal objects at interpreter startup.
The guard checks that the preexisting sys module is still in the ordinary heap
before taking ownership when the permanent generation is nonempty.

Two earlier trials moved the pause. Raising collection thresholds caused a
658 ms collection just after warmup. A second interpreter used roughly 1 GiB
more memory and a 2.296 s collection still followed decoding in the server.
Neither approach ships. In a temporary freeze trial, the longest full collection
during generation was 244 ms. The schema digest matched the baseline and the
follow-up allocation probe showed no immediate full collection after thawing.

TASK-16520.9.14 covers four existing tests that expected normal shutdown during
failed startup. The December 13 rollback change (624d4be3d9b) instead releases
resources acquired during admission. The fixture now registers the acquired pool
and verifies exactly one release after the worker finishes, including repeated
cancellation and late builder errors. Successful startup still uses normal shutdown.

## Stage 3. Fix template and worker startup

**Goal** Identify and move blocking work out of the 1.806 s startup interval.
**Success criteria** Keep setup ordered and ensure cancellation waits for owned work.
**Tests** Inline and deferred initialization, worker specification collection and rollback.
**Status** Complete. In the repeat baseline, template database work took 391 ms
and worker descriptor discovery took 101 ms on the main thread. Together with
adjacent setup these occupied a 757 ms heartbeat gap. Both synchronous operations
now use owned workers, and the lifecycle engine still launches tasks on its loop.
Six barrier tests failed before the fix. All 72 targeted tests passed afterwards,
including cancellation, deferred startup and lifecycle ordering.

## Stage 4. Verify a fresh PostgreSQL lifespan

**Goal** Repeat the same profile with default timeouts and pool bounds.
**Success criteria** Verify database setup, policies, rollups, media polling, schema
readiness and clean shutdown. Record residual stalls and attribution limits.
**Tests** Use separate AuthNZ and restricted content fixtures, recording 50 ms heartbeats.
**Status** Complete. TASK-16520.9.13 used a new Python 3.12.13 interpreter and
entered the real FastAPI lifespan after the test runs finished. The repository
fixtures supplied separate PostgreSQL databases for multi-user AuthNZ and the
restricted content role. As in TASK-16520.9.9, the jobs queue used its default
SQLite backend and `DISABLE_HEAVY_STARTUP=1`. The running AuthNZ pool reported
5 to 20 connections and a 60 s command timeout. No application timeout changed.

| Measurement | Fresh baseline | After fixes |
| --- | ---: | ---: |
| Full collection during type adapter construction | 903 ms | 17 ms |
| Full collection in jsonable_encoder | 888 ms | 160 ms |
| Template initialization, longest loop interval | 391 ms | 62 ms |
| Worker discovery, longest loop interval | 101 ms | 59 ms |
| Longest interval in the whole lifespan trace | 964 ms | 606 ms |
| Schema warmup duration | 20.60 s | 15.63 s |
| Lifespan entry to ready, approximately | 44.7 s | 33.8 s |

The intervals within template and worker setup are bounded by the phase edges.
The new phases took 241 and 125 ms with five and three intervening heartbeats.
The initial database and webhook window had 32 beats with a 62 ms maximum.
The content database policy check completed against the restricted fixture.
The LLM rollup completed in 176 ms. All 36 media polls (24 low, 12 default)
ran on worker threads, including a 593 ms poll. There were no media errors.

The schema cache was populated at admission and reused, with 2,376 paths and
3,601 component schemas. Sorted JSON SHA-256 matched the baseline exactly,
`b0359c482f6d82046726d6208c1bb197f76e12cc886824b29e23e635c0cc8e24`.
The collector was thawed with unchanged enablement and thresholds before
readiness. Shutdown completed and both disposable databases were released.

The remaining 606 ms interval overlapped study-pack job polling. Other samples
included privilege and module loading and audio-studio job polling. No measured
gap reached one second. These are individual runs under varying machine load.
The original 7.724 s and 6.472 s intervals remain retrospectively uncertain.

The two pytest groups passed 72 and 166 cases using their default timeouts.
Bandit reported zero findings in the seven Python files. Ruff passed on the
changed sections. The same nine preexisting diagnostics remain in main.py.
