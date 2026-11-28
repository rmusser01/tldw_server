# UserProfiles

Profile reads assemble AuthNZ identity, memberships, security, quotas and layered
overrides through `query_service.py` and `service.py`. `contracts.py` contains
only `ProfileReadRequest` and the intentional legacy-v1/clean-v2 **read** modes.
There are no flat single-update commands, planners, effect dispatchers or result
DTOs. The canonical typed implementation remains under `pipeline/`.

## Single-Update Ownership

`pipeline/composition.py` binds the catalog, planner, executor registry, version
and transaction gateways, effects, settings and bounded observations once.
Startup verifies the existing schemas and evaluations stores before publishing
the pool-bound service. Requests use the initialized service, not a readiness
fallback or a caller-owned connection. No domain module imports FastAPI or API
modules; `response_mappers.py` holds pure transport decisions, not responses.

`pipeline/command_service.py` samples one operation time, optionally prechecks
the expected version, plans once, then opens one bounded AuthNZ transaction.
Rejection and dry-run open no write transaction. Under the owned connection:

1. Membership preparation acquires the complete sorted actor/target users lock
   set before organization, team, membership, owner and authority rows. It
   rechecks transaction-local authorization and volatile target membership.
2. Read the pre-write composite version and recheck the expected version under
   lock. Even a versionless scalar command locks its target.
3. Execute normalized non-touch mutations in request order, preserving duplicate
   keys and membership ordinals. Connection-aware executors never acquire a
   second pool slot or provision schema.
4. Sample the post-write candidate and perform exactly one final target anchor
   touch. The result is
   `max(operation_time, before + 1us, after + 1us, intermediate_floor + 1us)`.
   Ordered transient inherited membership floors survive a later removal.
5. Run required effects and read the final composite version, then exit the
   transaction successfully before reporting applied keys or running best-effort
   effects. Body failures must escape through the rollback signal;
   a caught error is not permission to commit partial writes. Commit failure
   cannot report success or produce committed-update audit instructions.

`MembershipWriter` owns all membership DML, ordered locking and reauthorization
([ADR-085](../../../../Docs/ADR/085-authnz-membership-writer-transaction-and-version-ownership.md)).
The single command explicitly owns the outer profile anchor; the writer returns
the affected floors instead of touching that anchor independently.

## Bulk Exception (R19)

`update_service.py:UserProfileUpdateService` remains the actual bulk-only facade.
Its only external runtime constructor/import boundary is the **function**
`admin_profiles_service.bulk_update_user_profiles`, not the whole mixed admin
module. It uses the existing bulk caller's per-target transaction, scalar skip
policy, ordered duplicates, one-anchor finalization and per-target partial
success. Invalid dictionary roles still abort that target before mixed writes;
invalid scalar skips do not erase other valid bulk keys. Bulk audit metadata
describes committed targets only. The facade does not become a single-update
adapter, re-export or connection/mode compatibility shim.

## Quotas And Effects

Catalog-controlled `limits.*` values remain plain user overrides, including
null deletion. Current quota authority is the user's own value, otherwise the
most generous team value, otherwise the most generous organization value;
there is no implicit cap
([ADR-064](../../../../Docs/ADR/064-usage-quotas-per-user-limits.md)). Profile
limits do not write the legacy users storage-quota column or silently become
evaluations configuration writes.

Actual evaluations configuration writers reserve durable generations and
conditionally apply only the latest generation in their owned evaluations
store. Required process effects have bounded execution, kill/reap/acknowledge
ownership, and applied-generation-validated caches. This is a separate store,
not distributed atomicity with AuthNZ. Best-effort storage-quota invalidation
runs only after confirmed single-command commit; it can fail or be lost on
process exit, so it is not a durable outbox or a cross-process cache guarantee.
Bulk retains its existing invalidation timing and caller transaction ownership.

## Five Adapter Boundaries

The pure decisions in `response_mappers.py` preserve caller-specific policy:

- `map_v1_self_update`: v1 status/body/skips and caller-owned audit/serialization.
- `map_v2_self_update`: nested profile errors; dry-run accepted duplicates are
  returned without claiming the domain applied uncommitted mutations.
- `map_admin_single_update`: admin single policy, with scope checks and audit
  metadata still owned by the admin service.
- `map_chatbooks_restore`: only committed success permits restored counts;
  the workflow retains its generic rejection policy.
- `map_deprecated_email_update`: email-only sanitized failures and success-only
  deprecation headers; user response assembly remains in the endpoint.

`error_mapping.py` retains framework-free numeric/text legacy skip policy for
live bulk/API helpers. It is not the typed pipeline's failure classifier.

## Observability And Verification

Single-update metrics are closed counters: planner rejection, version conflict,
concurrency conflict, database busy, required-effect failure, rollback, commit
failure, transaction failure and best-effort failure. Labels are bounded
`code`, `phase` and `effect`, never submitted keys/values, user or scope IDs,
paths, secrets or exception text. Observation failure cannot relabel a committed
command. Existing profile read/bulk metrics retain their separate contracts.

`tests/UserProfile/test_stage2_import_boundaries.py` enforces imports, exact bulk
ownership, obsolete APIs, connection acquisition, evaluations configuration DML
and metric boundaries with executable negative controls.
`test_profile_write_boundaries.py` retains the full runtime users/membership DML
inventory and cold-import boundary. Behavioral tests cover typed policy,
contracts, planning, executors, SQLite transactions/concurrency, all five
adapters, actual bulk partial success, role policy, rollback and version floors.
Official isolated PostgreSQL controls are qualified separately; no SQLite run
is claimed as PostgreSQL evidence.

ADR assessment: this removal adds no durable decision. Accepted ADR064/085 and
Proposed [ADR-107](../../../../Docs/ADR/107-userprofiles-typed-transaction-pipeline.md)/
[ADR-108](../../../../Docs/ADR/108-evaluations-config-generation-and-worker-ownership.md)
remain unchanged. Task18 privacy/release qualification and later authoritative
dev integration are separate gates, not claims made by these module notes.
