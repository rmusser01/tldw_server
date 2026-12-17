# PR 5832 · ChaCha integration

No new ADR is required. [ADR-080](../../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) governs PostgreSQL checkout ownership. This merge retains both existing lifecycles.

## 1. Identify shared paths · Complete

The starting PR head was ca8d59c1870. The initial dev head was 598fad18843. The two branches changed the ChaCha runtime, its request-overhead test and the media ingest worker. Only the worker merged automatically.

## 2. Combine lifecycle and probe behavior · Complete

A regression test against dev alone recorded two probes for one cached owner. With the merged code two callers share a failed PostgreSQL probe and one replacement factory, even if a caller leaves. The runtime keeps the worker-owned initialization and shutdown handling from dev and the shared probe and pooled checkout behavior from RPG. The request tests cover default character state and request cost.

## 3. Verify the merged tree · Complete

The first merge, `43a69ce254c`, retained all changes unique to each parent. Of 410 dev paths and 255 RPG paths, only the three above overlapped. The second merge included dev through `9a208afc3b5`, adding workflow text metrics and shared deep research helpers without further conflicts.

- 184 checks passed across the ChaCha runtime, request lifecycle, error handling, workers and PostgreSQL integration. The PostgreSQL cases included multiplayer campaign continuation and per-request checkout ownership on PostgreSQL 18.
- 29 checks passed in a second run covering the final request-overhead file, ChaCha shutdown and tenancy, worker cancellation, MCP startup and OpenAPI generation. This run repeats some earlier cases.
- 34 checks passed for workflow text metrics and the backlog format ratchet. After the final dev update, 66 passed for the combined deep research and text metrics suites.
- Ruff passed on all three overlapping modules. Bandit found no production issues in those modules or the incoming workflow code. It reported only pytest assertions in tests. Compilation, task ID validation and whitespace checks passed.

[Automatic checks for PR #5832](https://github.com/rmusser01/tldw_server/pull/5832/checks) track the published head.
