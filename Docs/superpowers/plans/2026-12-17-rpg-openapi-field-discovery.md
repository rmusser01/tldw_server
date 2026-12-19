# OpenAPI model discovery during RPG server startup

[Draft PR 5832](https://github.com/rmusser01/tldw_server/pull/5832) follows up
on the [December 16 profile](2026-12-16-rpg-startup-responsiveness.md).

**ADR check** No new ADR required. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md)
governs lifecycle ownership and [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md)
governs database selection. Keep both unchanged. Field discovery data lives
only for one call to generate the schema.

## Stage 1. Reproduce the duplicate work · TASK-16520.15

**Goal** Count model field discovery across the naming, validation and
serialization passes using a model shared between input and output.
**Success criteria** Reproduce repeated work on the unmodified dependency
and compare the complete generated document against FastAPI's own output.
**Tests** Small nested models and a fresh process using the full application.
**Status** Complete. Before the change the four discovery regression cases
failed. FastAPI built each type three times for the small document. In two
simultaneous builds it performed 12 discoveries. The full application on both
FastAPI 0.165.2 and 0.142.4 produced 3,498 first calls and 3,589 repeats.

## Stage 2. Reuse field discovery · TASK-16520.15

**Goal** Reuse FastAPI's field wrappers only within a single document build.
**Success criteria** Preserve separate model sets, keep other apps independent,
release references on failure and retain native behavior on unsupported paths.
**Tests** Check serial, failed and simultaneous builds, recursive models,
aliases, computed fields, schema contracts and lifespan cleanup.
**Status** Complete. All 45 targeted tests passed with default timeouts,
including the four regression cases and a custom FastAPI hook fallback.

FastAPI resolves its recursive traversal functions through module globals.
The server creates private bindings for those functions and the generator
for one build. This keeps FastAPI's actual traversal and definition logic,
including separate sets of validation and serialization models. Only the
model-to-fields lookup is memoized. The cache is cleared on return or error.
There are no process-wide patches or persisted entries. If the entry points
or their module layout are incompatible, the native generator runs directly.
Recheck the call-count and parity tests when upgrading FastAPI.

## Stage 3. Measure and publish · TASK-16520.16

**Goal** Repeat PostgreSQL verification on the same PR with default timeouts.
**Success criteria** Confirm the complete sorted JSON digest, count actual
field discovery, check both databases, usage rollup, worker threads and
shutdown. Separate import time, readiness and heartbeat intervals.
**Tests** Run the affected suites and cold processes with isolated fixtures.
**Status** Complete. Every process finished usage rollup, database policy
setup, shutdown and teardown of both PostgreSQL fixtures. All 165 media
polls and 75 polls from the five affected workers in the three optimized
runs took place off the main thread.

### Verification method

Use separate disposable AuthNZ and restricted content databases from the
repository PostgreSQL fixtures. Use the previous multi-user profile with
SQLite Jobs and `DISABLE_HEAVY_STARTUP=1`. Confirm the 5–20 pool bounds and
60 s command timeout in the running server. Leave the app and test timeouts
at their defaults. Start a fresh interpreter for each cold run. Time import
separately, then record lifespan entry to first yield and sample a 50 ms
heartbeat through one second after admission.

Count calls to FastAPI's actual model-field builder in the schema thread.
Check the application cache identity at admission and compare SHA-256 of
the full schema encoded with sorted JSON keys. Compare within each version.
FastAPI 0.165.2 is in this project's dependency range. The earlier benchmark
environment uses 0.142.4, included here only to reproduce the previous setup.
Both use Python 3.12 and Pydantic 2.13.5.

| FastAPI | Baseline and optimized document digest |
| --- | --- |
| 0.165.2 | `5254ec714431862dcbd4f54f480af2eeb6a6a2c3495717303e87d7d03fb9f631` |
| 0.142.4 | `839a1e36605d0a9fbe785518255c7b6c648ae20c041b418979aefe95d00dd17d` |

### PostgreSQL cold runs

Each version inspected 3,498 distinct models. The 3,589 repeated calls went
to zero. Discovery built 22,375 fields instead of 45,201. All 2,376 paths
and 3,601 component schemas matched the corresponding native document.

| FastAPI | Generator | Import (s) | Lifespan (s) | OpenAPI (s) | Max gap (ms) | Rollup (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.165.2 | Native | 16.85 | 16.29 | 12.00 | 203 | 80 |
| 0.165.2 | Field reuse | 53.39 | 51.91 | 27.61 | 485 | 333 |
| 0.165.2 | Field reuse, second run | 55.77 | 52.09 | 30.39 | 473 | 433 |
| 0.142.4 | Native | 35.52 | 37.44 | 22.72 | 340 | 227 |
| 0.142.4 | Field reuse | 56.81 | 42.72 | 21.86 | 334 | 401 |

The host load increased substantially between runs. On 0.165.2, import
alone increased from 16.85 s to over 53 s. Both optimized cold runs missed
the earlier targets of 20 s after import and a 250 ms maximum heartbeat gap.
The 485 ms interval occurred in MCP initialization before schema generation.
These results establish elimination of duplicate discovery and schema parity.
They cannot establish an overall startup speedup.

### Same-process comparison

After the last 0.165.2 lifespan shut down, clear the app's schema cache,
collect garbage and force a complete schema build on the same routes.
Use the same large-schema GC scope and compare the full digest after each
build. The table excludes import, database initialization and digest checks.

| Order | Generator | Builder thread CPU (s) | Elapsed (s) |
| ---: | --- | ---: | ---: |
| 1 | Native | 17.19 | 37.97 |
| 2 | Field reuse | 12.09 | 26.30 |
| 3 | Field reuse | 11.75 | 23.47 |
| 4 | Native | 15.64 | 33.85 |

All four digests matched. Mean builder CPU time fell from 16.41 s to 11.92 s
(27.4%) and mean elapsed time fell from 35.91 s to 24.89 s (30.7%).
These are two samples per generator on one busy host.

### Checks

The 45 targeted tests passed in 74.42 s with default timeouts. They cover
discovery counts, recursive and computed fields, concurrent builds, fallback
hooks, schema caching, application reload, cancellation and startup rollback.
Ruff passed on both new files and the modified import was formatted. The
nine existing findings in `main.py` were unchanged. Bandit reported no
findings across the three Python files.
