# RPG WebUI and usage rollup timeouts

Follow-up to [the Solo run](../evidence/TASK-16500/README.md). ADR required: no. [ADR-021](../../ADR/021-services-lifecycle-startup-and-shutdown.md) governs startup ownership and stop events. Keep the existing worker lifecycle, database settings and WebUI deadlines.

## 1. Five timed-out flows · TASK-16500.1

Complete. The CPU profiles showed repeated whole-document role queries while React Query was still rendering. Locate controls by their text or labels, check the selected controls' accessible names, and wait for chat eligibility and archive transitions. All five passed in 0.360–0.536 seconds each. All 45 tests in the three affected files passed together with unchanged defaults.

## 2. First usage rollup · TASK-16500.2

In progress. Trace the first transaction and synchronous work on the startup loop. Reproduce the cause, add regression coverage and verify aggregation with the PostgreSQL fixtures. Keep the pool and deadlines unchanged.

## 3. Split PostgreSQL configuration · TASK-16500.4

In progress. The startup trace found the policy installer loading the AuthNZ URL when a different PostgreSQL content store was already configured. Verify the selection and reuse the content backend under [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md). Keep opt-in policy setup for SQLite.

## 4. Verification · TASK-16500.3

Planned. Run the nine RPG files and request-timeout tests together with default Vitest and Testing Library waits. Record the result and the targeted backend and lint checks.
