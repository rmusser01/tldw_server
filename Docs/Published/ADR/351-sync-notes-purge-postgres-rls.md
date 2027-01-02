# ADR-351: Enforce PostgreSQL forced owner RLS on Sync Notes deletion and purge tables

**Status:** Proposed
**Date:** 2026-12-21
**Backfilled from:** not backfilled
**Decision owner:** Repository maintainer
**Related task:** TASK-16943
**Related spec/plan:** `Docs/ADR/313-permanent-notes-purge-barriers.md`, `Docs/ADR/324-dev-pr-backend-static-ratchets.md`

## Decision

Enforce PostgreSQL row-level security (`ENABLE ROW LEVEL SECURITY`, `FORCE ROW LEVEL SECURITY`, and an owner-scoped `CREATE POLICY sync_notes_purge_owner` matching `owner_id = NULLIF(current_setting('app.current_user_id'::text, true), ''::text)` for both `USING` and `WITH CHECK`) on all 9 `Sync_DB` Notes deletion and purge tables (`sync_notes_deletion_barriers`, `sync_notes_deletion_home`, `sync_notes_purge_ack`, `sync_notes_purge_attachment_ids`, `sync_notes_purge_blob_receipts`, `sync_notes_purge_plans`, `sync_notes_purge_product_proofs`, `sync_notes_purge_progress`, `sync_notes_purge_replicas`).

Install these policies atomically inside `SyncDatabase.ensure_schema()` on PostgreSQL via `Helper_Scripts`-tracked DDL in `tldw_Server_API/app/core/DB_Management/backends/pg_rls_policies.py`. Require all PostgreSQL reads and writes on these tables to flow through pooled `PostgreSQLBackend` operations so `app.current_user_id` is applied from `scope_context`, with no `app.is_admin` bypass and no fail-open empty-scope fallback. Explicit single-owner internal/CLI/retention helpers running outside an authenticated HTTP request context establish a non-escalating `sync_owner_rls_scope(owner_id)` that sets `scoped_context(user_id=owner_id)` only when no active `scope.user_id` is present.

## Context

Under [ADR-313](313-permanent-notes-purge-barriers.md), Sync v2 added 9 tenant-owned `sync_notes_*` tables carrying `owner_id TEXT NOT NULL` to record permanent Notes deletion barriers, proofs, plans, progress, replica registrations, acknowledgments, and blob custody receipts. Because `Sync_DB` supports shared multi-tenant PostgreSQL deployments, shipping these tables without forced RLS left cross-tenant isolation dependent solely on application `WHERE` clauses and blocked promoting `test_rls_coverage_ratchet.py` into `dev` PR CI under [ADR-324](324-dev-pr-backend-static-ratchets.md).

Additionally, `_existing_owner_rows()` in `notes_deletion_home.py` opened a raw `backend.connect()` connection on PostgreSQL, bypassing `PostgreSQLBackend._apply_scope_settings()`, which would fail closed under forced RLS unless converted to a scoped pooled transaction.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Add all 9 `sync_notes_*` tables to `rls_coverage_baseline.txt` | Rubber-stamps newly added multi-tenant PostgreSQL tables into legacy debt instead of protecting permanent deletion/purge ledgers at the database layer. |
| Add an `app.is_admin = '1'` bypass policy for retention/background paths | Weakens least-privilege isolation on permanent deletion barriers; every retention/CLI call already knows the single `owner_id` it is servicing. |
| Let `sync_owner_rls_scope(owner_id)` unconditionally override `scope_context` | Would allow a buggy cross-tenant caller inside an authenticated request to escalate its own DB session to another user's `owner_id`, defeating forced RLS. |

## Consequences

- All 9 `sync_notes_*` tables enforce database-level owner isolation on PostgreSQL even for table-owning non-superuser roles (`FORCE ROW LEVEL SECURITY`).
- Unscoped PostgreSQL queries (`app.current_user_id` empty) and admin-without-user contexts observe zero rows and cannot mutate rows.
- Authenticated HTTP requests preserve their request-bound `scope_context.user_id`; `sync_owner_rls_scope(owner_id)` never overrides an active user scope.
- `_existing_owner_rows()` uses a pooled transaction under `sync_owner_rls_scope(owner_id)` instead of raw `backend.connect()`.
- Together with `TASK-16942`, all 44 `dev` RLS ratchet regressions are eliminated, unblocking promotion of `test_rls_coverage_ratchet.py` into `DEV_STATIC_LINT_TESTS`.

## Follow-up

- Promote `tldw_Server_API/tests/CI/test_rls_coverage_ratchet.py` into `DEV_STATIC_LINT_TESTS` once `TASK-16942` and `TASK-16943` are merged on `dev`.
- Extend the same forced-owner RLS pattern incrementally to the remaining legacy `sync_*` tables currently recorded in `Helper_Scripts/ci/rls_coverage_baseline.txt`.
