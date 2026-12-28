# MCP media and OpenAPI startup pauses

[PR 5832](https://github.com/rmusser01/tldw_server/pull/5832) follows
the [field discovery measurements](2026-12-17-rpg-openapi-field-discovery.md).
The earlier 485 ms maximum occurred in MCP initialization. The 473 ms maximum
occurred in the schema build. A heartbeat interval includes the requested
50 ms sleep and any scheduling delay.

**ADR check** No new ADR required. [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs the database backend and [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md)
governs lifecycle ownership. Preserve both, the schema contract and all
readiness, polling and timeout settings.

## Stage 1. MCP media startup · TASK-16520.17

**Goal** Locate synchronous database and health operations in MCP startup.
**Success criteria** Leave the loop available while media work is blocked,
retain worker connection cleanup and avoid publishing an abandoned database.
**Tests** Block media creation and health checks, exercise cancellation
and test portable database reads and writes.
**Status** Complete. The original media factory took 231 ms on the loop,
followed by 36 ms of synchronous database probes and disk checks. The caller
observed all of this in one heartbeat interval. Three tests reproduced loop
ownership or missing connection cleanup before the fix. Database creation
now runs in an owned worker and returns context-specific connections there.
Pool initialization remains on the app loop. A cancelled startup drains and
discards an unpublished database handle. The health worker owns its entire
transaction and uses the media session's connection scope.

## Stage 2. OpenAPI generation · TASK-16520.18

**Goal** Measure heap inspection, garbage collection and the full schema
builder separately. Address the cause of the long heartbeat interval.
**Success criteria** Preserve complete document equality, application
isolation, error handling and the host collector's configuration.
**Tests** Focused discovery, memory lifetime, warmup and lifecycle checks.
**Status** Complete. In the reproduction, the serializer dumped the entire
OpenAPI model in one 760 ms call. No heartbeat or independent Python sampler
ran during that call. The observed interval was 788 ms. A 440 ms generation
2 collection followed during JSON encoding. The earlier 473 ms observation
identified the build phase. These finer timings come from the reproduction.

Three tests reproduced full-document dumps and model fields retained into
validation. Release the discovery cache before validation. Validate document
metadata once and use the installed FastAPI model for groups of at most 128
paths or component schemas. Assemble the validated maps in order and let
FastAPI apply its usual JSON encoding. The native path is unchanged for
small documents. This bounds entry count per dump, not the size or complexity
of an individual entry. No global FastAPI or GC settings change.

## Stage 3. Cold verification · TASK-16520.19

**Goal** Compare cold processes with actual readings for host load and idle CPU.
**Success criteria** Verify the schema, rollup, policy setup, worker threads
and clean shutdown with default timeouts and PostgreSQL pool settings.
Report any contention separately from normal-load measurements.
**Tests** Fresh interpreter and the repository's isolated PostgreSQL fixtures.
**Status** Complete. Three fresh processes passed the normal-load entry criteria
and the startup checks on December 18.

### Method

Use the repository's separate AuthNZ and restricted content PostgreSQL
fixtures, multi-user mode, SQLite Jobs, Python 3.12 and FastAPI 0.165.2.
Retain the previous RPG profile with `DISABLE_HEAVY_STARTUP=1`. Check the
5–20 pool limits and 60 s command timeout in the running app. Start each
sample in a new interpreter. Measure import separately from the first
lifespan yield. Track system CPU idle time from before import through
readiness and record the one-minute host load average. For this 18-core
host look for a one-minute load at or below 18 and at least 20% idle CPU
over ten seconds before starting a normal-load run. Record availability
during the run too. This is a measurement convention for this host.

### Availability for normal-load verification

Between 09:35 and 10:21 Pacific on December 17, 2026, three monitoring
windows produced 276 ten-second samples. The lowest one-minute load was
56.33 on 18 logical CPUs. Idle CPU averaged 0.31% and peaked at 2.7%.
No sample qualified for the normal-load rerun. Other workloads were left
untouched. Verification resumed on December 18.

### Normal-load starts on December 18, 2026

All three runs used PR 5832 head `83fe7c0a66f`, Python 3.12.13 and the
profile above. Each start time is Pacific. Idle before startup covers the
preceding ten seconds. Idle during startup covers import through the first
lifespan yield. Load is the one-minute average at each boundary.

| Start | Initial load | Idle before | Load at ready | Idle during | Import (s) | Lifespan (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17:49:03 | 17.07 | 36.3% | 21.66 | 11.4% | 24.811 | 15.987 | 40.816 |
| 17:50:50 | 17.26 | 60.3% | 16.72 | 31.8% | 12.893 | 14.714 | 27.610 |
| 17:51:53 | 16.66 | 21.6% | 16.88 | 17.0% | 17.420 | 12.809 | 30.236 |

| Start | Longest MCP interval (ms) | Longest OpenAPI interval (ms) | Maximum interval (ms) | Usage rollup (ms) | Media polls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 17:49:03 | 137.9 | 139.8 | 139.8 | 112.6 | 21 |
| 17:50:50 | 65.3 | 217.1 | 217.1 | 102.5 | 21 |
| 17:51:53 | 117.2 | 115.4 | 157.4 | 274.7 | 15 |

Each process used the default 5–20 AuthNZ pool and 60 s command timeout.
Both policy installers succeeded on the restricted content database.
MCP media creation, health probes and all 57 media polls across the default
and low queues ran off the main thread. Heartbeat monitoring continued for
one second after admission. The cached schema was reused at first yield.
All three sorted documents matched the counts and digest below. Each
process shut down normally and both PostgreSQL fixtures completed teardown.

Only the second run also averaged at least 20% idle CPU through readiness.
The first and third encountered additional contention after admission to
the test. The median total was 30.236 s. These samples verify correctness
under the documented entry conditions and do not establish a latency bound.

### High-contention diagnostic runs

| Measurement | Baseline | Updated |
| --- | ---: | ---: |
| CPU idle through readiness | 1.50% | 0.83% |
| One-minute load at readiness | 201.58 | 111.30 |
| Import | 80.29 s | 48.75 s |
| Lifespan to ready | 64.04 s | 42.10 s |
| Longest interval in MCP | 278 ms | 72 ms |
| Longest interval in OpenAPI | 788 ms | 213 ms |
| Longest Pydantic dump | 760 ms | 92 ms |
| Longest generation 2 collection | 440 ms | 148 ms |
| Maximum heartbeat interval | 788 ms | 246 ms |
| Usage rollup | 356 ms | 272 ms |

Host contention varied, so the elapsed time differences do not establish
a general startup speedup. Three heartbeats ran during updated media
creation. The updated schema used 49 dumps, including the metadata, with
at most 128 entries each. Both processes produced 2,376 paths and 3,601
component schemas with the same sorted JSON SHA-256 digest.

`5254ec714431862dcbd4f54f480af2eeb6a6a2c3495717303e87d7d03fb9f631`

### Regression checks

All 199 targeted tests passed in 197.04 seconds with default timeouts. They
cover the media module, cancellation with a pending database or open probe
transaction, schema counts and equality, OpenAPI contracts, collector
restoration, application reload, lifecycle and rollback. Bandit reported zero
findings in the four touched Python files. Ruff found no new issues. The
existing media module retains 51 unrelated findings.
