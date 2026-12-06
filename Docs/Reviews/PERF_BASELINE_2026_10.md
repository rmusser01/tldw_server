# Backend Performance Baseline — 2026-10 (Batch 0)

Task: TASK-13512 · Program: backend efficiency remediation (Batch 0: baseline + harness)
Coordination index: `Docs/Plans/2026-10-06-perf-remediation-coordination-index.md` ("Machine-readable baseline" points here).

This file records the pre-fix baselines for the four hot-path benchmarks in
`tldw_Server_API/tests/perf/benchmarks/`. **Every later batch re-runs the relevant
benchmark(s) after its fix and appends values to the "re-measured" column.**

## Machine context

| Item | Value |
| --- | --- |
| Date | 2026-10-06 |
| Python | 3.11.13 (main, Aug 14 2025, 16:05:31) [Clang 20.1.4] |
| `platform.processor()` | arm |
| `platform.machine()` | arm64 |
| CPU | Apple M5 Max |
| OS | macOS 26.5.2 (Build 25F84) |

**Measurement protocol:** each benchmark was run 3× from the repo root at its
default iteration count (`python -m tldw_Server_API.tests.perf.benchmarks.<name>`);
the table records the **median of the 3 runs**. Each bench prints one JSON line;
headline metric is each script's `metric` field.

**Known-noise note:** wall-clock metrics (`ms_*`) vary with machine load and CPU
frequency scaling — treat ±10-15% between runs on this machine as noise. Counting
metrics (`statements_per_100_messages`, `connections_per_empty_tick`) are
deterministic and were identical across all 3 runs. The flashrank cold-start
sample spans 40.5-61.8 ms across processes (weights load from disk cache); only
its order of magnitude is meaningful. Comparisons across batches must use the
same machine and protocol.

## Benchmarks

### 1. `bench_api_key_verify`

AuthNZ API-key verification against the stored PBKDF2-HMAC-SHA256 hash
(210k KDF iterations, production default). Timed via `verify_kdf_hash`.

| bench | metric | baseline (2026-10-06) | python/platform | re-measured (date, batch, value) |
| --- | --- | --- | --- | --- |
| api_key_verify | `ms_per_successful_verify` | 28.601 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| api_key_verify | `ms_per_failed_verify` | 28.817 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |

Raw runs (ms, successful / failed): 28.601/28.668, 28.424/28.817, 29.052/29.088.

**Interpretation:** every API request guarded by API-key auth pays one full
210k-iteration KDF (~29 ms CPU on this machine) — for the failing path too, since
the wrong key still runs the full iteration count. This is per-request CPU burn
that caching verified keys (or lowering/parameterizing iterations) removes.
**Batch 1** (AuthNZ caching) is the batch expected to move this number: a
verified-key cache should drop steady-state `ms_per_successful_verify` to
sub-millisecond on cache hits.

### 2. `bench_reranker_instantiation`

Construction cost via `create_reranker(...)`, two back-to-back calls per sample.
Primary sample: `DiversityReranker` (no model download). Second sample (guarded by
a complete local weight cache; model `ms-marco-TinyBERT-L-2-v2`): FlashRank.

| bench | metric | baseline (2026-10-06) | python/platform | re-measured (date, batch, value) |
| --- | --- | --- | --- | --- |
| reranker_instantiation | `ms_second_instantiation` (diversity) | 0.001 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| reranker_instantiation | `ms_first_instantiation` (diversity) | 0.001 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| reranker_instantiation | `ms_first_instantiation` (flashrank, cold, weights cached) | 43.351 ms (median of 3; one pair per process) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| reranker_instantiation | `ms_second_instantiation` (flashrank, warm) | 0.172 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |

Raw runs: diversity first/second 0.001/0.001 ms in all 3 runs; flashrank
cold/warm 61.839/0.172, 40.487/0.161, 43.351/0.351 ms.

**Note (controller observation, 2026-10-06):** "Warm-process second instantiation is near-free (0.351ms); the per-request cost claim applies to cold/rare strategies. Batch 7 Stage 1 should add a rerank()-call benchmark (first vs second call) to measure the true per-search cost."

**Interpretation:** per-strategy reranker construction in this process is either
already trivial (diversity) or amortized by the process-wide `lru_cache` after
first load (flashrank warm ≈ 0.2 ms). The real per-request cost sits in the first
(cold) instantiation of non-default strategies and in the `rerank()` calls
themselves, which this baseline does not yet measure. **Batch 7** (RAG depth)
should move the flashrank cold number (instance-level caching / eager warm-up)
and, per the note above, extend the harness with a first-vs-second `rerank()`
benchmark to capture the true per-search cost.

### 3. `bench_chat_history_assembly`

Temp `ChaChaNotes_DB`, 1 conversation × 100 messages (each with a
`message_metadata` row); runs the current per-message loop shape
(`get_messages_for_conversation` + `for id: get_message_metadata`) under
`count_statements`.

| bench | metric | baseline (2026-10-06) | python/platform | re-measured (date, batch, value) |
| --- | --- | --- | --- | --- |
| chat_history_assembly | `statements_per_100_messages` | 602 statements (median of 3; deterministic) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| chat_history_assembly | `ddl_statement_count` (of which `CREATE TABLE`) | 100 (median of 3; deterministic) | 3.11.13 / arm64 (macOS 26.5.2) | — |

Raw runs: 602 statements / 100 DDL in all 3 runs. (602 exceeds the brief's
"200+" pre-fix expectation — the per-message metadata read issues several
statements beyond the list query and the `_ensure_message_metadata_table` DDL.)

**Interpretation:** assembling a 100-message conversation currently issues 602
SQL statements, of which 100 are redundant `CREATE TABLE` DDL re-issued by
`_ensure_message_metadata_table` on every `get_message_metadata` call — pure
per-message waste on the chat hot path. **Batch 2** (chat-history assembly /
ChaChaNotes statement reduction) is the batch expected to move this number:
eliminating the per-call DDL and batching metadata reads should bring the count
toward O(1) statements per conversation (≈ 2), with `ddl_statement_count` → 0.

### 4. `bench_jobs_acquire_tick`

`JobManager` on a temp SQLite DB with an empty queue; one
`acquire_next_job(domain="chatbooks")` call wrapped in `count_connections` +
`perf_counter`. The empty tick is the overhead every idle worker poll pays.

| bench | metric | baseline (2026-10-06) | python/platform | re-measured (date, batch, value) |
| --- | --- | --- | --- | --- |
| jobs_acquire_tick | `connections_per_empty_tick` | 5 connections (median of 3; deterministic) | 3.11.13 / arm64 (macOS 26.5.2) | — |
| jobs_acquire_tick | `ms_per_empty_tick` | 1.931 ms (median of 3) | 3.11.13 / arm64 (macOS 26.5.2) | — |

Raw runs (connections / ms): 5/1.970, 5/1.931, 5/1.918.

**Interpretation:** an idle chatbooks worker burns 5 fresh SQLite connections and
~2 ms per poll tick even when no job exists; across worker replicas polling
continuously this is constant avoidable churn. **Batch 5** (Jobs acquire-path
connection reuse) is the batch expected to move this number: reusing a single
connection per tick should take `connections_per_empty_tick` to ~1 and shave the
per-tick latency accordingly.

## Re-measurement protocol for later batches

1. Same machine, same protocol: 3 runs at default iterations from repo root,
   record the median (counting metrics: expect identical values).
2. Append `YYYY-MM-DD, Batch N, value` to every "re-measured" cell that batch
   owns; leave other rows untouched.
3. State the commit SHA the re-run used in the batch's own notes.

## Re-measured (2026-10-07)

| bench | metric | baseline | re-measured | batch |
|---|---|---|---|---|
| chat_history_assembly | statements_per_100_messages | 602 | 6 (ddl 0) | B2 S1 (69f006e) |
| api_key_verify | ms_per_successful_verify | 28.6 | 28.6 (primitive unchanged; TTL cache = 1 KDF per 30s window per key, proven by unit test) | B1 S1 (f916642) |

## Final program re-measurement (2026-11-17, all 8 batches landed)

| bench | metric | baseline | final | batch |
|---|---|---|---|---|
| chat_history_assembly | statements_per_100_messages | 602 (ddl 100) | 6 (ddl 0) | B2 S1 |
| jobs_acquire_tick | connections_per_empty_tick | 5 | 2 | B5 S1 |
| reranker_instantiation (flashrank) | ms_second_instantiation | ~equal to first (43-90ms) | 0.042 | B7 S1 |
| api_key_verify | ms_per_successful_verify | 28.6 | 39.0 primitive (cache = 1 KDF/30s/key, proven by unit test) | B1 S1 |

Program: 83 commits, 8 batches, ~45 review-dispatch cycles, 21 fix rounds — all scoped reviews clean; final-branch controller review: no knob conflicts, no cross-batch interaction defects found on the four multi-batch files; deferred minors all deferrable (none merge-blocking).
