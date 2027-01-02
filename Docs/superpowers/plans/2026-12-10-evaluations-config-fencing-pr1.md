# Evaluations Configuration Fencing (PR 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fence every live SQLite evaluations configuration writer without changing evaluations entitlements, quota authority, or profile callers.

**Architecture:** The existing store owners provision a separate per-user generation ledger. Bounded child processes reserve and conditionally apply complete configurations; the limiter reads committed snapshots without an entitlement cache. DB Management owns the SQLite statements, while Evaluations owns configuration resolution and the worker lifecycle.

**Tech Stack:** Python, asyncio, stdlib subprocess and SQLite, pytest.

**Spec:** [Approved Stage 2 split design, PR 1](../specs/2026-12-10-userprofiles-stage2-split-design.md#pr-1-evaluations-configuration-writes). **Tracking:** TASK-16439. **Planning base:** `abf356d739c46b1eb0c049a28cb9e121322d27c1`. **Reference:** Task 12 and commit `60fc34981e` from [PR #3696](https://github.com/rmusser01/tldw_server/pull/3696); port the protocol, not the old files wholesale.

**Baseline:** On the planning source tree, 29 admission, minute/reset and no-cost tests passed without skips. The shared venv lacked the repo-pinned `fsrs`; an isolated temporary dependency and prewarmed tokenizer cache resolved collection and kept the test live-network guard enabled. This is baseline evidence only.

## Global Constraints

- Scope is current default creation, expiry reset, and direct tier upgrades. Keep usage counters, tracking/settlement, the Resource Governor, PostgreSQL evaluations CRUD, and all profile writers/startup paths unchanged.
- Keep canonical per-user database selection, the existing default-store initialization, and `UserTier` / `RateLimitConfig` imports from `user_rate_limiter.py`. Runtime repository operations must not create files, upgrade schema, or rewrite unrelated columns.
- Preserve dev's complete configured FREE reset and in-transaction recheck of a concurrent renewal, naive timestamps as UTC, offset-aware expiry, malformed historical expiry behavior, partial CUSTOM with omitted burst set to zero, and ignored retired cost caps. Do not touch the inherited email-change or account-lock fixes.
- No dependency, API contract, workflow, gate, or queue change. No AuthNZ integration, profile readiness scan, or typed profile quota dispatch in this PR. The original draft and source branch stay intact; its Change summary waiver does not transfer; do not merge or arm either PR.
- **ADR required: yes.** Carry the existing [proposed configuration/worker ownership decision](https://github.com/rmusser01/tldw_server/blob/92bfcda5ec4191c8463b360442d599fd3f4136f7/Docs/ADR/108-evaluations-config-generation-and-worker-ownership.md) at an ID verified free on live dev and open PRs. Preserve [ADR-020](../../ADR/020-db-management-per-user-paths-and-content-backend.md), [ADR-064](../../ADR/064-usage-quotas-per-user-limits.md), and [ADR-120](../../ADR/120-backend-aware-evaluations-persistence.md). Do not add an independent architecture rule or change accepted ADRs.

## Approved review revisions (2026-12-11, supersede corresponding steps below)

1. Direct upgrades reserve for 10 seconds; implicit writers never supersede a live reservation. Combine automatic reservation and apply under one immediate lock. Read again while a renewal is pending, with a bounded wait; recover abandoned tokens after expiry. A late expired token cannot apply.
2. Require coordinated stop, upgrade, and restart of all writers; no rolling upgrade or live downgrade.
3. Bound process concurrency and include launch in ownership. Test cancellation at launch, during cleanup and after commit; test fatal cleanup in isolation. Require process-group supervision for fatal shutdown.
4. Compare full snapshot versus token-only reads. Prefer a fresh snapshot without a duplicate entitlement cache if comparable; this replaces TTL/eviction and removes stale refill risk.
5. Keep real SQLite contention and renewal-under-lock tests alongside gateway races.
6. Cover between-phase reads, exhaustion, concurrent first reads and process saturation.

**Implemented interfaces:** The ledger stores a reservation expiry as well as both generations. Direct writes use reserve(user_id) and apply(user_id, token, config); ensure(user_id, free) handles implicit creation and reset. StoredRateLimitConfig.active(now) checks expiry. The gateway exposes read, write and ensure. These replace the intent parameters and cache hooks in the initial steps. The full-snapshot local benchmark took 95 ms vs 101 ms token-only (best of three batches of 1,000); not a production latency estimate. See [ADR-323](../../ADR/323-evaluations-config-generation-and-worker-ownership.md).

## Review Focus

- An older reserved worker resumes after a newer complete write: only the newer values persist and duplicate apply cannot advance the ledger (Stage 1).
- Legacy grant, audit metadata, and retired cost values survive repeated provisioning; read-only checking an absent store creates neither directory nor file (Stage 1).
- A timed-out/cancelled child cannot write later; an unreaped child fails closed without an unbounded wait (Stage 2).
- An expiry reader sees an expired row just before renewal: the real writer-lock check preserves the renewed row and expiry (Stages 1 and 3).
- Independent instances, or a read already in flight when another writer commits, cannot cache/serve old limits on later requests; cancellation after commit and failed freshness reads are covered (Stage 3).

## File Map

| Path | Responsibility |
| --- | --- |
| `tldw_Server_API/app/core/DB_Management/evaluation_rate_limit_config_schema.py` | Managed SQLite ledger creation and legacy backfill. |
| `tldw_Server_API/app/core/DB_Management/evaluation_rate_limit_config_repo.py` | SQL, persisted row types, and guarded configuration transactions without imports from Evaluations. |
| `tldw_Server_API/app/core/DB_Management/Evaluations_DB.py` | Connect the helper to the existing SQLite schema lifecycle. |
| `tldw_Server_API/app/core/Evaluations/rate_limit_config_models.py` | Canonical tier and configuration model plus conversion at the persisted-row boundary. |
| `tldw_Server_API/app/core/Evaluations/rate_limit_config_process.py` | Child protocol, deadlines, terminal cleanup, and async gateway. |
| `tldw_Server_API/app/core/Evaluations/user_rate_limiter.py` | Existing limiter schema hook, public tier API, and cache wiring. |
| `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_{generations,process,boundaries}.py` | Ledger, real child lifecycle, and configuration writer ownership. |
| `tldw_Server_API/tests/Evaluations/test_evaluation_admission.py` | Real races, application routes, and expiry/entitlement behavior. |
| `Docs/ADR/README.md`, `Docs/Published/ADR/README.md`, and the new Proposed ADR in both trees | Current decision record and published mirror. |

### Stage 1: Managed SQLite Ledger and Guarded Writes

- **Goal:** Provision and exercise the new ledger on real active SQLite stores.
- **Success Criteria:** No entitlement created by a reservation alone, stale writes are rejected, and each successful apply commits the entire configuration with its applied generation.
- **Tests:** `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_generations.py`.
- **Status:** Complete

**Interfaces:** In `evaluation_rate_limit_config_schema.py`, implement `provision_config_generations(conn: sqlite3.Connection) -> None` (within the owner's transaction) and `migrate_config_generations(db_path: str) -> None` (existing file only). In `evaluation_rate_limit_config_repo.py`, define frozen `StoredRateLimitConfig` (tier string, five integer limits, raw optional expiry string) and `ConfigState` (optional row, reserved and applied integers). `config_expiry(config: StoredRateLimitConfig) -> float | None` keeps dev's UTC and malformed-value rules; `config_expired(config: StoredRateLimitConfig, *, now: float) -> bool` returns true at `expires_at <= now` and is shared with the limiter. `RateLimitConfigRepository(db_path: str)` exports `verify_ready() -> None`, `read(user_id: str) -> ConfigState`, `reserve(user_id: str, *, intent: ConfigIntent) -> int | None`, and `apply(user_id: str, generation: int, *, intent: ConfigIntent, config: StoredRateLimitConfig) -> ConfigState | None`. `ConfigIntent` is `Literal["default", "expiry", "tier"]`; `None` means the automatic write is no longer needed or the reservation is stale, not an acknowledged write.

- [x] **Write storage regressions first.** `test_legacy_config_backfill_is_idempotent` asserts (0, 0) for legacy grants, compares full rows and audit trigger definitions before/after, and reprovisions after an apply without resetting counters. Exercise fresh/lazy limiter and managed existing-store migration entry points. `test_existing_schema_check_works_during_another_write` opens a verified store while another connection holds a writer lock; schema checking an already-provisioned store must not require a write lock. `test_observation_never_provisions_a_store` calls readiness/read/migrate against absent paths, checks that no directory/file appears, and verifies reads in an unmigrated existing file do not backfill it.
- [x] **Write ordering regressions.** `test_stale_or_replayed_generation_does_not_apply` pauses token 1, reserves token 2 via a second connection, applies it, then asserts token 1 and a replay of token 2 return `None` with exact unchanged persisted state. Check reservation with no prior row leaves `config is None`. `test_apply_failure_rolls_back_config_and_generation` uses a real aborting SQLite trigger and asserts neither write persists; a later reservation succeeds. `test_implicit_reserve_cannot_supersede_committed_renewal` starts with an expired row, commits a tier update, then asserts that an implicit reset cannot reserve or consume a token. Also verify the reverse order: an explicit renewal reserved after an automatic token makes that automatic apply stale.

  ```python
  assert (older, newer) == (1, 2)
  assert repo.apply(user_id, older, intent="tier", config=old_config) is None
  assert repo.apply(user_id, newer, intent="tier", config=old_config) is None
  assert repo.read(user_id) == ConfigState(new_config, newer, newer)
  ```

- [x] **Run RED:** `python -m pytest -q tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_generations.py`. Expected: new contract absent; no pre-existing case is relaxed.
- [x] **Implement the two DB Management files and schema hooks.** Use ledger `user_rate_limit_config_generations` with `0 <= applied_generation <= reserved_generation`, integer guards and no counter wrap. Backfill existing config IDs at zero without rewriting config. Attach after successful creation of `user_rate_limits` in `UserRateLimiter._init_database` and after v5 creates/verifies the configuration table on the SQLite path in `EvaluationsDatabase.initialize_sqlite_schema`; don't alter the numbered migrations. Preserve the verified-store read-only fast path; the managed upgrade rechecks under the writer lock if provisioning/backfill is needed. Existing-file upgrade uses `mode=rw` and `BEGIN IMMEDIATE`; reads use `mode=ro` and a single snapshot for row plus counters. Missing ledger with a persisted row is a failure, not a generation-zero fallback. Reserve/apply use `BEGIN IMMEDIATE`, a 200 ms SQLite busy deadline, parameterized SQL and the explicit column list from dev. Check eligibility again within each transaction: default writes only when absent, expiry reset only while expired, tier write only while the reservation matches. Advance applied in the same transaction as the UPSERT; an exception rolls both back. Do not change the usage connection policy. No startup scan or guarantee for mixed-version writers that bypass the ledger.
- [x] **Run GREEN:** rerun the storage regressions plus `python -m pytest -q tldw_Server_API/tests/lint/test_db_management_logic_imports.py`. Review scoped diff, compile and Bandit the touched Python, run hooks, then commit with the TASK-16439 reference. Keep active limiter DML in its existing place until Stage 3.

### Stage 2: Bounded Configuration Gateway

- **Goal:** Isolate each reserve/apply operation from request cancellation and preserve acknowledged commit versus unknown result.
- **Success Criteria:** Timeout/cancellation ends and reaps a child before return; only a validated result from a reaped process can acknowledge a commit.
- **Tests:** `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_process.py`.
- **Status:** Complete

**Interfaces:** In `rate_limit_config_process.py`, implement `ConfigProcessRunner(*, timeout: float = 5.0, terminate_timeout: float = 0.25, kill_timeout: float = 1.0)` with `async run(operation: str, payload: dict[str, Any]) -> Any`; `ConfigWriteGateway(db_path: str, *, runner: ConfigProcessRunner | None = None)` with `async verify_ready() -> None`, `async read(user_id: str) -> ConfigState`, and `async write(user_id: str, *, intent: ConfigIntent, config: StoredRateLimitConfig) -> ConfigState | None`. `workers_ready() -> bool` exposes the fatal latch without installing a profile startup check.

- [x] **Write process regressions first.** `test_busy_writer_does_not_block_event_loop` holds a real SQLite write lock, ticks the loop, and checks that the bounded child fails without a write. `test_timeout_kills_and_reaps_ignoring_child` uses a real child that signals entry and ignores terminate, confirms hard kill/reap, and verifies no late data write. `test_cancellation_reaps_before_propagating` gates cancellation on a start signal, not a sleep. `test_unreaped_child_latches_not_ready_and_calls_fatal_handler` injects only the unreachable reap condition; assert the production fatal path is selected and no further writes start. `test_invalid_worker_result_cannot_acknowledge_a_write` checks unexpected exit/malformed response, redaction, and no retries. `test_gateway_commits_through_real_children` reserves/applies and verifies a persisted complete row, matching token and a reaped child before success.

  ```python
  assert child.returncode is not None  # already reaped when control returns
  assert repo.read(user_id).config is None  # timed-out before apply
  ```

- [x] **Run RED:** `python -m pytest -q tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_process.py`. Expected: no bounded runner/gateway; deterministic synchronization must reach each asserted process condition once implemented.
- [x] **Implement the runner.** Port the fixed `sys.executable` child invocation and structured result from the reference. Use fixed operation names, no shell, private temporary I/O, and sanitized failure outcomes; the child imports DB Management's persisted types and operations, not `user_rate_limiter` or app startup. Reserve and apply run in separate children. Await with monotonic deadlines; on timeout or cancellation terminate, wait, kill if needed, then confirm reap using cancellation-shielded cleanup. If reap cannot be confirmed, latch unready and use the existing proposed supervisor-fatal exit (`70`); no fake timeout success or retry of an ambiguous operation. Bounded off-loop read/verify must remain read-only, even when abandoned. Keep validation and eviction ordering covered at the active limiter boundary in Stage 3.
- [x] **Run GREEN:** rerun process and generation tests, plus `tldw_Server_API/tests/Evaluations/unit/test_no_evaluation_cost_caps.py`. Review scoped diff, compile/Bandit and run hooks. Commit with TASK-16439.

### Stage 3: Active Limiter Writers and Cache

- **Goal:** Replace every active configuration write path without regressing current dev behavior.
- **Success Criteria:** Config writes occur only through the gateway, a renewal wins the former expiry race, and independent instances cannot serve old generations on subsequent reads.
- **Tests:** `tldw_Server_API/tests/Evaluations/test_evaluation_admission.py` and `tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_boundaries.py`.
- **Status:** Complete

**Interfaces:** Preserve `UserRateLimiter._get_user_config(user_id: str) -> RateLimitConfig` and `await UserRateLimiter.upgrade_user_tier(user_id, new_tier, expires_at=None, custom_limits=None) -> bool`. Move `UserTier` and `RateLimitConfig` to `rate_limit_config_models.py`; re-export both, keep `RateLimitConfig.for_tier(tier: UserTier) -> RateLimitConfig`, and add `encode_config(config: RateLimitConfig, expires_at: datetime | None) -> StoredRateLimitConfig` and `decode_config(config: StoredRateLimitConfig) -> RateLimitConfig`. Cache/worker state is the frozen stored shape; return a separate public config object. One gateway binds to each limiter's exact `db_path`; `_run_db` remains the off-thread usage path, not the config writer. Retarget fixture injection to the actual config lookup.

- [x] **Write the failing live-path/ownership tests.** `test_other_limiter_invalidates_applied_generation` primes two real instances for one DB, upgrades via one and asserts the other sees the new value before TTL expiry. `test_failed_generation_read_does_not_serve_cached_config` warms an entry and then fails the real gateway read, asserting no cached success. `test_all_config_dml_is_owned_by_repository` inventories configuration SQL and ensures default/reset/tier all use the gateway without allowing new statements elsewhere. Read historical migrations as schema/test fixtures, not as active writer exemptions.

  ```python
  assert (await reader._get_user_config(user_id)).tier is UserTier.FREE
  assert await writer.upgrade_user_tier(user_id, UserTier.PREMIUM)
  assert (await reader._get_user_config(user_id)).tier is UserTier.PREMIUM
  ```

- [x] **Run RED:** `python -m pytest -q tldw_Server_API/tests/Evaluations/test_evaluation_admission.py tldw_Server_API/tests/Evaluations/unit/test_rate_limit_config_boundaries.py`. Expected: stale cross-instance cache or old writer ownership, not failure to start the app.
- [x] **Wire the limiter and retarget existing race synchronization.** Remove `_store_user_config` and use child-backed writes for tier and implicit config. Use one bounded reload if a competing reservation made an implicit write stale or unnecessary; accept only a now-active row, otherwise surface failure at the existing boundary. Do not retry reserve/apply on a timeout, unknown result, or stale tier token. Evict the canonical string slot before acknowledging success and on interrupted/failed acknowledgement; use a detached slot or equivalent so an in-flight old read cannot republish after eviction. TTL remains 60 seconds, capped by expiry; every cache use requires a matching applied generation and another expiry/slot check after the await. Generation/read failure is not permission to serve cached limits. Preserve `False` for non-cancellation upgrade failure, propagate cancellation, and only acknowledge a tier write once apply/reap and eviction finish.
- [x] **Preserve dev regressions without weakening them.** In `test_expiry_reader_respects_concurrent_renewal`, pause the reset after its real expired read, commit a newer tier through the real fenced writer, then resume the reset and assert the stored tier values and expiry, including in a fresh instance. In `test_old_inflight_read_cannot_republish_after_upgrade` and `test_committed_renewal_invalidates_cache_when_caller_is_cancelled`, pause after a real snapshot or real commit respectively. The parent fake clock in `test_expiration_boundary_persists_configured_free_entitlement` cannot change the child clock: exercise equality with an explicit `now` on production `config_expired`, and run actual child expiry with real past/future stored grants. Keep UTC/offset/malformed timestamp, exact persisted FREE fields, untouched other users, partial CUSTOM, and retired-cost assertions, plus the mounted route, minute/reset, and usage checks.
- [x] **Run GREEN:** run Stage 1-3 tests together with `tldw_Server_API/tests/Evaluations/{unit/test_user_rate_limiter_minute_exact_and_reset.py,unit/test_no_evaluation_cost_caps.py,test_rate_limits_view_resolver.py,integration/test_rate_limits_endpoint.py}` in the project venv. Check the run summary is green without test selection changes or new skips. Review scope, compile/Bandit and run hooks. Commit with TASK-16439.

### Stage 4: Exact-Head Release Qualification

- **Goal:** Independently qualify the first successor PR on current dev before publication.
- **Success Criteria:** Release evidence is tied to the final base/head, with no inherited fix lost, no new security findings, and no active review blockers; any opened PR is unarmed.
- **Tests:** Stages 1-3, relevant existing release checks and live OpenAPI comparison.
- **Status:** In Progress

- [x] **Confirm scope and base.** Fetch authoritative dev before qualification; replay only this disarmed branch if needed and compare its exact diff. Reinventory active `user_rate_limits` writers; review that `AuthNZ`, profile caller/lifetime code, usage tables, and the backend/workflow gates did not change. Verify proposed ADR numbering against current dev and open PRs; add its Proposed source/mirror pair and index entries. Record that the typed ordered-effects integration is later, not active scope here.
- [ ] **Run appropriate release checks.** In the project venv with network guard enabled, run the Stage 3 suite plus `tldw_Server_API/tests/Evaluations/{test_evaluations_migration_cli.py,test_evaluations_stage2_user_isolation_and_usage_accounting.py,test_daily_usage_ledger_reconciliation.py,test_evaluations_backend_dual.py}`, `tldw_Server_API/tests/lint/{test_layering_contract.py,test_db_management_logic_imports.py}`, and `tldw_Server_API/tests/CI/{test_test_quality_ratchet.py,test_openapi_contract_artifacts.py,test_backlog_task_format_ratchet.py}`. Run compile, Ruff, touched-path Bandit per ADR-005 and normal pre-commit. Use `Helper_Scripts/export_openapi_schema.py` with the same controlled config on exact dev and the candidate; compare live-exported fingerprints and paths in temporary files to establish unchanged API. Use the actual backend CI selectors for the affected lane; document any fixture/dependency blockers and reproduce provably inherited failures on exact dev before attributing them. Do not replace affected local verification with the old draft's receipts or loosen checks.
- [ ] **Record evidence and request an independent whole-branch review** using `superpowers:requesting-code-review`; include base/head, worker cleanup, renewal ordering, cache freshness, owner paths, ADR, and scoped release results. Address valid findings with their own regression where applicable and repeat affected gates. Record actual results in TASK-16439 via backlog-py, end with a clean qualified branch, and verify final head evidence before publication.
- [ ] **Open PR 1 only** against current `dev` after the applicable release checks pass. Link the ADR, task, evidence and reference PR; explicitly note the remaining three slices and the separate human Change summary requirement. Preserve original #3696. Do not arm or merge; TASK-16439 stays In Progress pending verified landing.
