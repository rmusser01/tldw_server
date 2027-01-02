# RPG WebUI and usage rollup timeouts

Follow-up to [the Solo run](../evidence/TASK-16520.9/README.md). ADR required: no. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md) governs startup ownership and stop events. Keep the existing worker lifecycle, database settings and WebUI deadlines.

## 1. Five timed-out flows · TASK-16520.9.1

Complete. The CPU profiles showed repeated whole-document role queries while React Query was still rendering. Locate controls by their text or labels, check the selected controls' accessible names, and wait for chat eligibility and archive transitions. All five passed in 0.360–0.536 seconds each. All 45 tests in the three affected files passed together with unchanged defaults.

## 2. First usage rollup · TASK-16520.9.2

Complete. The first LLM rollup opened a transaction before synchronous content schema setup ran on the startup event loop. A cold trace measured a gap of at least 41.8 seconds inside migrations and policy installation. A second connection holding the PostgreSQL installer lock for 65 seconds reproduced the incident with a 156.17-second loop gap, a transaction `TimeoutError` and a failed rollup tick.

Run synchronous backend resolution, installation and verification in one owned worker thread. Startup still waits for the checks, and cancellation drains the worker before rollback. The scheduler, PostgreSQL pool and 60-second command deadline are unchanged.

With the same lock holder the first LLM rollup completed 0.383 seconds after opening the transaction, before the installer acquired the lock. The later trace included a separate 101.6-second scheduling gap, so elapsed startup time is unsuitable for a speed comparison. The ordering and the database result are the checks here.

## 3. Split PostgreSQL configuration · TASK-16520.9.4

Complete. The installer used the AuthNZ URL when a different PostgreSQL content store was configured. Mandatory installation now reuses the content backend under [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md) and aborts when unavailable. SQLite retains opt-in setup for a future PostgreSQL target.

On a fresh FastAPI lifespan with separate PostgreSQL fixtures, the first rollup completed in 0.307 seconds. The installer finished on the content database after 25.868 seconds and both policy checks succeeded before startup completed. A separate 2.3-second pause was sampled in media ingest polling after policy installation. Shutdown completed and the fixtures closed.

The 39 backend tests passed, including startup, cancellation, unavailable storage, restricted PostgreSQL roles, user and daily usage totals and LLM aggregation. Ruff passed. Bandit reported the same four existing pytest assertion findings as the baseline and no production findings.

## 4. Verification · TASK-16520.9.3

Complete. From `apps/tldw-frontend`, run the following command using the repository configuration.

```sh
./node_modules/.bin/vitest run ../packages/ui/src/components/RPG/__tests__ ../packages/ui/src/utils/__tests__/request-timeout.test.ts --maxWorkers=1 --reporter=verbose
```

All 149 tests in 10 files passed together in 50.49 seconds. No timeout overrides or retries were used. Targeted ESLint and Prettier passed.

| Previously timed-out flow | Duration |
| --- | ---: |
| Open Solo and display the scene | 476 ms |
| Archive and restore | 269 ms |
| Link and unlink a character chat | 357 ms |
| Create a map and place a hidden token | 478 ms |
| Advance a Fate character | 200 ms |
