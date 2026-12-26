# PrivilegeMaps

PrivilegeMaps inspects FastAPI route dependencies and AuthNZ privilege catalog
data to produce route-to-scope maps, summaries, cached snapshots, and trends.
It is an operations and admin-observability helper for answering which endpoints
use which RBAC scopes, roles, and rate-limit resources.

## Start Here

- Core service: `service.py`.
- Route inspection: `introspection.py`.
- Startup/cache helpers: `startup.py`, `cache.py`, `snapshots.py`, and
  `trends.py`.
- API endpoint: `app/api/v1/endpoints/privileges.py`.
- Schemas: `app/api/v1/schemas/privileges.py`.
- Tests: `tests/Privileges/`.

## Responsibilities

- Collect deterministic route registry data from a FastAPI app instance.
- Join route dependency data with the AuthNZ privilege catalog.
- Cache expensive summaries and expose snapshots/trends for admin views.
- Surface unknown or mismatched scopes so endpoint wiring can be corrected.

## Module Map

- `introspection.py` walks routes and extracts security/rate-limit dependency
  metadata.
- `service.py` builds summaries and high-level map responses.
- `cache.py` stores computed maps with TTL and route-signature invalidation.
- `snapshots.py` and `trends.py` record point-in-time summaries for comparison.
  Trend snapshots replace repeated timestamps per bucket in one transaction.
  Baselines use the latest record at or before the window start, falling
  back to the earliest later record. Missing history contributes zero counts.
- `startup.py` wires collection into app startup when enabled.

## How It Connects

- AuthNZ owns privilege catalog definitions and role/permission data.
- `privileges.py` exposes admin endpoints and can create Jobs for heavier
  snapshot/export workflows.
- Logging helpers add request IDs to privilege operations.

## Snapshot creation and export

Each synchronous request gets a new UUID. A background job keeps its allocated
ID across deliveries. The first committed header and details win, and a failed
transaction can be retried. Historical timestamp IDs remain readable.

CSV and JSON exports page by `row_index` and release the database connection
before sending each page. Both skip malformed and non-object JSON rows. The
ETag and JSON total count only exported objects. SQLite and PostgreSQL 16 or
later count these objects in the database. Earlier PostgreSQL versions need a
bounded validation pass before the response starts. Use `prepare_export` and
`iter_export_details` for streaming. The direct `export_snapshot` method
collects the full result for callers that require a list.

## Extension Points

- Add derived views in `service.py` when an admin UI needs a new rollup.
- Keep route extraction deterministic; route-order churn makes snapshots noisy.
- Add persistent cache backends behind the existing cache shape rather than
  embedding DB calls in introspection.

## Testing

- Introspection and service behavior: `tests/Privileges/test_privilege_introspection.py`
  and `tests/Privileges/test_privilege_service_sqlite.py`.
- Endpoint and schema aliases: `tests/Privileges/test_privilege_endpoints.py` and
  `tests/Privileges/test_privilege_schema_aliases.py`.
- Cache/snapshot behavior: `tests/Privileges/test_privilege_cache.py` and
  `tests/Privileges/test_privilege_snapshot_retention.py`.
- SQLite and PostgreSQL trend behavior and statement counts: `tests/Privileges/test_privilege_trend_batches.py`.

## Report scope and availability

An empty multi-user account set yields empty buckets and zero-user snapshots.
Only single-user mode can supply the local identity when account data is absent.
A failed required account, grant or membership read returns HTTP 503. Snapshot
jobs also stop before saving a record when these reads fail.

Organization reports grouped by team count active users selected for that
organization. Omitting the organization includes teams across the system.
Global organization trends start fresh under `__global_v2__` because older
`__global__` rows can mix organization and system-wide counts. Those rows
remain subject to normal retention. Explicit numeric organization IDs and
team-only reports continue using their previous baselines.

## Gotchas

- Inspecting dependencies should not execute endpoint logic or require provider
  configuration.
- High-cardinality route metadata can make snapshots noisy; normalize labels
  before adding new fields.
