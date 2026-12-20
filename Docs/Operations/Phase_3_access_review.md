# Phase 3 access review

TASK-16933 covers the 343 table names and 130 mounted method/path entries in the two CI baselines at `410fc93a8e3`. These counts describe the source inventory. They do not measure exposure in any particular installation.

* [Table register](phase3_table_review.csv) lists ownership fields, DDL locations, representative SQL references and the access decision or remaining verification for each name. Paths start at `tldw_Server_API/app/`. DDL coordinates refer to the pre-change working tree. SQL references point to the start of representative literal statements at the baseline commit. Blank examples mean no sample was identified. Dynamic SQL and storage adapters may use other paths.
* [Route register](phase3_route_review.csv) lists the method, path, handler, source, dependencies and access decision. Paths start at the repository root. Handler names are the stable lookup if lines move. Dependencies are from the pre-change app with the route guard's feature flags.

The [inventory test](../../tldw_Server_API/tests/CI/test_phase3_access_review.py) checks both sets against the original sorted entries. Future CI baselines can shrink independently. No new exemption was added.

## Database decisions

| Names | Decision | Evidence or remaining work |
| ---: | --- | --- |
| 50 | Fixed | The [ChaCha bootstrap](../../tldw_Server_API/app/core/DB_Management/chacha/schema_bootstrap.py) now verifies [forced PostgreSQL policies](../../tldw_Server_API/app/core/DB_Management/chacha/private_owner_rls.py) for 27 client, 20 user and three workspace tables. |
| 2 | Existing policy | [Media policy construction](../../tldw_Server_API/app/core/DB_Management/media_db/schema/features/postgres_rls.py) uses dynamic identifiers for media visibility and pending clone keywords. Check the deployed catalog as well. |
| 15 | Migration | Replacement names end in `_new`, `_v60` or `_v61`. Confirm migrations completed and no abandoned copies remain. The final table needs its own control. |
| 1 | Service lease | A circuit breaker lease tracks a probe holder. Only service code should manage probes. |
| 58 | SQLite source | The declaration module uses SQLite without an identified PostgreSQL path. Verify the file selected for each account and check filters in any shared file. |
| 217 | Verification open | Includes shared services, account and credential stores, worker queues, media, collections, sync and names used by multiple stores. See each row for the required boundary. |

The remaining CI baseline has 293 names. No database-wide safety claim follows from an owner column, an example query or a declaration in an SQLite module. The guard also reports 28 dynamically named creation statements outside this fixed inventory. Run the guard to get the current locations. Check those against the deployed catalog separately.

The new policies check both existing and proposed rows against the bound session owner. Workspace activity, operations and bindings follow the parent workspace, consistent with workspace sources. Recording an actor does not grant access. The additional `flashcard_keywords` join has no direct owner column and requires both parents. Schema bootstrap creates the formerly lazy PostgreSQL grammar, manuscript version and persona setup tables before applying policies. A checkout whose owner binding fails is discarded. SQLite keeps its existing storage model.

The [restricted-role tests](../../tldw_Server_API/tests/DB_Management/test_chacha_study_tables_rls.py) inspect the full new policy inventory and exercise representative private reads, deletes, writes, parent links, owner repair and workspace behavior. They do not exercise every API operation on every table.

### What to verify before a shared deployment

1. Run the current ChaCha bootstrap as the schema migration owner against a restored staging copy first. Use the normal application initialization path with the PostgreSQL content backend. Drain active writers for the production migration. The repair runs on reopening a current v92-or-later schema as well as on fresh setup. No manual version edit is needed.
2. Inspect existing owner values, especially legacy `unknown` and empty values. Reconcile rows with authoritative ownership records before moving them. No data is reassigned by this change. Check custom policies before rollout. An unexpected policy or an unverified catalog prevents startup. Keep a backup and do not disable row security to bypass this check.
3. Open the migrated database as the normal non-superuser role without `BYPASSRLS`, with access to the required tables and sequences but no migration-version write permission. Validate two separate accounts and a worker using their normal credentials. Check the migration owner and runtime paths separately.
4. Prioritize provider secrets, OAuth state, connector credentials and shared media derivatives in the remaining register. Verify actual runtime grants and authorized owner, organization and service operations on each deployed backend. For shared SQLite paths test two users against the same file. For per-user stores verify different file paths. A universal owner predicate would interfere with login, delegated membership and worker operations.

## Route decisions

The MCP catalog connection test now uses the same authentication dependency as catalog listing. The other 129 entries remain visible to CI. The guard walks FastAPI dependencies and cannot recognize every inline, network or capability check.

| Entries | Reason for retaining the exception |
| ---: | --- |
| 33 | Setup reads and writes use setup-specific dependencies. First-run writes also enforce setup state where indicated. Completed MCP tool setup requires system configuration permission. |
| 18 | WebSockets verify credentials during the handshake or first authentication frame. The [matrix](../../tldw_Server_API/tests/AuthNZ/test_websocket_route_auth_matrix.py) checks missing, revoked and valid credentials. Resource-level permissions still apply. |
| 21 | Authentication, federation, invitations, OAuth callbacks and explicitly enabled demo authentication have their own credential exchange. Keep MCP demo authentication disabled in production. |
| 17 | Nine integration endpoints and eight capability endpoints use request verification, provider challenges, shares, tickets or active prototype sessions. Verify provider settings, expiry and revocation for enabled integrations. |
| 16 | Health probes support monitoring. Internal readiness checks loopback. Restrict any detailed component probes that should be private. |
| 22 | Public UI, public resources and feature discovery support clients before sign-in. Review the 14 discovery entries for deployment-specific model, backend and configuration visibility. |
| 2 | Provider validation uses a caller credential. The sandbox fallback denies unmatched paths. |

For production, set `TLDW_PRODUCTION=1` or the equivalent recognized environment. Setup writes require an authenticated administrator or the authorized single-user principal even on loopback. Arrange that credential before first use. Keep setup private. Leave remote setup disabled unless required. Only enable `TLDW_SETUP_TRUST_PROXY` when the proxy strips client-supplied forwarding headers and supplies a consistent client address. Forwarded local writes require explicit trust. The setup read rules are unchanged.

## Verification

Activate the project environment and run the following from the repository root with the supported Python runtime. PostgreSQL integration tests use the project's isolated database fixture.

```sh
source .venv/bin/activate
export PYTHONPATH="packages/tldw_profile_core/src:apps/mcp-unified/src${PYTHONPATH:+:$PYTHONPATH}"
python Helper_Scripts/ci/rls_coverage_ratchet.py
python Helper_Scripts/ci/route_auth_ratchet.py
python -m pytest -q tldw_Server_API/tests/CI/test_phase3_access_review.py \
  tldw_Server_API/tests/DB_Management/test_chacha_study_tables_rls.py \
  tldw_Server_API/tests/DB_Management/test_chacha_postgres_session_scope.py \
  tldw_Server_API/tests/DB_Management/unit/test_postgres_scope_failure_discards_connection.py \
  tldw_Server_API/tests/Setup/test_setup_deps_remote_admin.py \
  tldw_Server_API/tests/unit/test_mcp_catalog_endpoints.py \
  tldw_Server_API/tests/AuthNZ/test_websocket_route_auth_matrix.py
```

ADR assessment for TASK-16933 found no new architecture decision. The changes apply the existing ChaCha owner model and [ADR-018](../ADR/018-resource-governance-endpoint-policy-and-route-map.md).
