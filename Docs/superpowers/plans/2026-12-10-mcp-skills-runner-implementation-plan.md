# Strict MCP Skills Snapshot And Model-Only Runner Implementation Plan

> **For agentic workers:** Use superpowers:subagent-driven-development or
> superpowers:executing-plans after plan approval. Work in order, start with
> failing behavior tests, and review each stage before committing.

**Task:** `TASK-2294.3.3`

**Design:** [MCP Skills model-only runner](../specs/2026-07-23-mcp-skills-model-only-runner-design.md)

**Reviewed base:** `dev` at `abf356d739c46b1eb0c049a28cb9e121322d27c1`.
Revalidate the listed entry points against current `dev` before implementation.
The generic execution foundation and managed model port from `TASK-2294.3.1`
and `TASK-2294.3.2` are already present.

**ADR check:** Required. Proposed
[ADR-152](../../ADR/152-mcp-skills-runner-execution-boundary.md) records the
durable boundary between owner-scoped Skill verification and paid execution.

**Goal:** Add an independently authorizable, disabled-by-default `skills.run`
tool that sends one eligible, owner-verified Skill to one fixed model, without
tools or supporting files. No nested execution, new provider path, new
idempotency implementation, or Skills-specific logic in `protocol.py`.

**Boundaries:** Skills owns file capture and eligibility. DB_Management owns
registry queries and checkout release. The MCP runner owns input, rendering,
dispatch, and outcome mapping. The existing completion port owns provider
identity, credentials, quota/accounting, moderation, egress, cancellation,
and native transport. Shared MCP execution owns authorization and replay.

Use an isolated worktree and activate the project `.venv` before running
Python, test, or lint commands. Commands below run from that worktree's root;
set `PYTHONPATH="$PWD/apps/mcp-unified/src:$PWD"` to load workspace sources.
Use existing pytest fixtures and fake ports/transports. No live paid calls.

## Stage 1: Strict Parse And Capture
**Goal**: Produce bounded, immutable main-file evidence without interpreting
supporting files or changing the permissive Skills parser.

**Success Criteria**: Current bytes, identity and inventory are verified
together; uncertain visibility is not observable as eligibility.

**Tests**: `tldw_Server_API/tests/Skills/unit/test_skill_execution_snapshot.py`
(new, expanded in Stage 2); existing `test_skill_parser.py`.

**Status**: Complete

- [x] Draft and link proposed ADR-152 after checking latest `dev` and pending
  ADR PRs. Follow ADR-020 and ADR-080; reference proposed ADR-086 through
  ADR-088 and ADR-092 without changing their status.
- [x] Start with strict parser and no-follow capture tests. Cover exact key and
  type allow-lists, mixed aliases, duplicate keys, YAML graph/tag features,
  exact and over-limit byte/node/depth cases, UTF-8 and controls, and
  malformed/unknown values. Cover a missing or replaced directory, symlink or
  non-regular main file, early extra-entry refusal without entry opens, a
  limit-plus-one read, and pre/post-capture identity and inventory changes.
- [x] Implement private capture and strict parse in
  `tldw_Server_API/app/core/Skills/execution_snapshot.py` (new). Use the
  existing PyYAML parser events and a bounded core-type construction step;
  reject prohibited features and limits before constructing values. Permit only
  the design's exact typed values, not legacy scalar conversions. Separate
  structural validity from model visibility and supported execution mode. Keep
  strict input limits at 500,000 main bytes and 16,384 frontmatter bytes, 64
  nodes, depth 4. Test bounded read even when file metadata looks small.
- [x] Start from the trusted owner's directory, not a registry path; open
  components with fd-relative no-follow semantics and identity checks. Use a
  bounded no-follow inventory check that stops at the first unexpected entry.
  Verify the selected directory's exact spelling and inode with a bounded
  owner-directory name lookup, including on case-folding filesystems.
  Open only `SKILL.md`, nonblocking/no-follow, check regular-file identity
  before reading, and recheck the named directory/file and captured
  device/inode/size/mtime/ctime afterwards. An unsupported platform is
  unavailable; there is no path-walk fallback. Keep handles for the final
  revalidation added in Stage 2. Extra entries return `skill_not_found` with
  no digest attempt, even if another eligibility reason also applies.
- [x] Run the two parser/capture suites and review lock/descriptor ownership,
  error boundaries, and read-only parser compatibility before committing.

Stage 1 verification: 89 focused tests passed. The broader Skills and MCP
Skills run passed 470 tests and skipped 21 for unavailable PostgreSQL.
Independent review findings are addressed; compilation and Bandit passed.

## Stage 2: Owner-Scoped Reconciliation And Release
**Goal**: Return one verified, versioned snapshot and no database handles.

**Success Criteria**: No unrelated rows, no incomplete digest, no dispatch
after a failed close; both SQLite and PostgreSQL retain isolation.

**Tests**: The snapshot unit suite, `tldw_Server_API/tests/Skills/unit/test_skill_registry_queries.py`,
and the Skills integration suites for registry owner isolation, PostgreSQL
schema, and checkouts.

**Status**: In Progress

- [x] Add tests for audit-only/missing/degraded resolver, purpose and digest
  binding, no aggregate sync, exact owner identity, ignored stored paths, no
  write for invalid/hidden/ineligible files, insert and active-row CAS, deleted
  row refusal, a same-name replacement at the same version, and final
  revalidation after mutation. Include two owners with the same name and an
  unowned legacy row under the existing PostgreSQL fixture/role.
- [x] Add the targeted operation in `execution_snapshot.py`; reuse the
  canonical asset ID and filesystem-digest construction from
  `Skills/skills_service.py`. Do not call the bundle walk, discovery cache,
  sync, or constructor side effects of the read-only service. Require an
  available enforcing/hardened `ContextIntegrityResolver`, match the exact
  single-file digest with `purpose="skill_execution"`, and verify the distinct
  raw-byte SHA-256 against the active row before returning a snapshot.
  Distinguish resolver unavailability from ordinary per-asset denial.
- [x] Serialize read and selected-row write using the same `skills/.trash.lock`
  and OS lock primitive as existing mutations. If needed, add a narrow
  descriptor-relative acquisition path to
  `tldw_Server_API/app/core/Infrastructure/distributed_lock.py` for a regular,
  identity-checked lock file; keep the existing callers unchanged. Bound the
  lock wait by the caller's remaining snapshot time, not the Trash default.
  Hold directory/file identity through row revalidation; fail closed on
  mutation, conflict, or replacement without retrying. Refuse pending
  replacement backups for this name or UUID; CRUD recovery owns those files.
- [x] Use explicit trusted `RequestContext.user_id` and
  `RequestContext.db_paths["chacha"]` in the MCP loader added in Stage 3. Validate
  the canonical positive user identity and owner-bound DB target before opening
  it; pass `client_id=str(user_id)` for PostgreSQL RLS. In
  `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py`, extend the existing
  active-row CAS with an optional UUID predicate if needed. Scope all access
  through the canonical registry API. Insert only an eligible owner row or
  update the captured active UUID/version; never restore, tombstone, or adopt
  any row. Verify returned name, UUID, version, hash and file evidence before
  handing out the frozen snapshot.
- [x] Build/capture/release in a single synchronous operation. Use
  `chacha_operation(independent=True)` for PostgreSQL; never close the shared
  pool or borrow the caller's active checkout. It owns PG only. For SQLite,
  release the task-owned checkout on the same worker, propagating errors; add
  an opt-in strict route in the DB abstraction if required, without changing
  the legacy best-effort checkpoint/close behavior. Assert actual release
  before the result is usable and include injected close failures on both
  backend paths. Do not create a missing owner database during a run.
- [x] Run focused tests and review logs at the sink for path, content, and raw
  exception leakage, including sources below the loader. Fix only selected
  runner call paths. Verify SQLite and the real PostgreSQL fixture path.
- [ ] Run the PostgreSQL cases in CI before declaring this stage qualified.
  The Linux `gap-verified-4` shard includes Skills on the nightly/release
  tiers of `.github/workflows/ci.yml`; a light PR check alone is insufficient.

Stage 2 local verification (2026-12-11): 603 passed, 22 PostgreSQL cases
skipped by the fixture; the final focused rerun including SQLite replacement
passed 105 tests. Compilation and Bandit passed.

Local follow-up (2026-12-13, `1678d20074`): all 22 PostgreSQL integration
cases passed with no skips, including same-name owners, unowned legacy rows
and checkout release. Docker was unresponsive, so the repository fixtures
used a temporary loopback PostgreSQL service via `TEST_DATABASE_URL` with
`TLDW_TEST_NO_DOCKER=1` and `TLDW_TEST_POSTGRES_REQUIRED=1`. Snapshot, DB
and registry-query unit tests passed (114). Hosted CI remains outstanding.

## Stage 3: Bounded Rendering, Dispatch, And Worker Ownership
**Goal**: Validate, capture/release, render, and call one managed completion port.

**Success Criteria**: Queue/close/cleanup cannot silently spend one another's
budget; abandoned work cannot return a result or dispatch.

**Tests**: `tldw_Server_API/app/core/MCP_unified/tests/test_skills_runner_module.py`
(new); existing `test_skills_module.py`, `test_tool_execution_outcomes.py`,
`test_model_completion_adapter.py`, and Skills `test_skill_executor.py`.

**Status**: Complete locally (no host registration)

- [x] Add fake-port tests for schema and immutable server identity, combined
  character/byte boundaries including boilerplate, repeated placeholders, one
  dispatch after verified release, stable errors and breaker domains, and
  no call after any invalid or unavailable state. Use events and fake/short
  deadlines for queued admissions, lock/DB delays, cancellation during
  capture/release/port, late completion/exception, worker-slot exhaustion,
  shutdown, and timely receipts with delayed cleanup. Assert no provider
  dispatch after a cancelled/timed-out snapshot.
- [x] Add `skills_runner_settings.py` for strict, immutable operator selectors
  and per-field resource limits. Validate the overall timeout relationship
  at module initialization.
- [x] Add `tldw_Server_API/app/core/MCP_unified/modules/implementations/skills_runner_module.py`.
  Validate exact schema, no payload overrides, and
  no SQL sanitizer for argument text. Project only explicit authenticated user
  and active team/organization fields into `ModelInvocationIdentity`; reject
  booleans and malformed IDs, use the documented canonical decimal user form
  populated by the server, and assign a new server UUIDv4 for a new dispatch.
- [x] Preserve existing shell-token and placeholder substitution semantics
  without importing the executor into the runner. Keep the old read-only
  behavior; share pure substitution logic only where it stays equivalent.
  Count the final combined characters and bytes before joining materialized
  output. Charge each replacement before retaining it, including repeated raw
  arguments; handle indexed replacements, their interaction with the raw
  argument pass, and long indices without unbounded integer conversion or
  intermediate expansion. Test exact bounds, multi-byte text, escaped
  arguments, and differential examples against `SkillExecutor` within limits.
- [x] In `modules/base.py`, expose the existing absolute module deadline to
  the admitted operation via a scoped, task-local accessor (reset on every
  exit). Preserve other modules' timeout and breaker behavior. Budget snapshot
  work including release as the smaller of its configured budget (default 5s,
  1..15s) and remaining module time after `run + cleanup + 1s`. Reject if
  insufficient before starting capture and immediately before dispatch. The
  effective module timeout starts before the semaphore and late admission.
  Validate at startup that it covers the configured sum (default 75s).
- [x] Own each bounded `asyncio.to_thread` capture through completion; await
  without implicitly abandoning or cancelling the worker. On timeout/caller
  cancellation, set cooperative stop, discard the result, and retain
  worker capacity until the actual thread finishes. Do not start an unbounded
  backlog or keep a late exception in logs. Drain worker and managed port
  lifecycles through the existing server/registry deferred shutdown contract.
  Keep caller cancellation distinct from a neutral local snapshot failure.
- [x] Call `ManagedModelCompletionPort.complete` directly once with the fixed
  prompts and validated limits. Do not wrap it in another provider deadline,
  detached task, fallback, or retry. Map trusted `ModelCompletionFailure`
  codes/domains to fixed `ExpectedToolFailureReason` entries in
  `tldw_Server_API/app/core/MCP_unified/execution_outcomes.py`. Use distinct
  enum entries when one public code can be neutral or counted; do not accept
  a free-form reason or breaker action. Only shared infrastructure contributes
  among expected provider failures. Preserve moderation as `llm_policy_refused`,
  cancellation propagation, and the adapter's timely accepted receipt. Emit
  only the exact success payload, with zero tools/supporting files.
- [x] Run the focused suites; review task lifetime, deadline scope, safe
  telemetry, and the end-to-end checkout-before-port test before committing.

Rendering checkpoint (2026-12-13): `skills_runner_prompt.py` builds an
in-memory request from already validated inputs. No module, checkout or
model call is wired. The 29 focused tests include differential substitution,
allocation ceilings on repeated placeholders and port-compatible selector
checks. The four existing regression suites passed 269 tests. Independent
review findings were addressed; Ruff, compilation and Bandit passed.

Execution checkpoint (2026-12-13): the runner consumes typed module
dependencies, including a late resolver lookup. Those two config fields
landed here so tests could exercise the module without host registration.
The adapter retains its existing failure codes and carries bounded response
detail for tool calls, envelope overflow and text overflow. Policy replacement
text is validated before receipt publication. The runner checks both the
original deadline and current port readiness before the single direct call.

Independent review follow-up: reserve time during queueing and admission;
keep invalid context breaker-neutral; refresh port health without caching;
bound registry shutdown while retaining the shared cleanup task, including
repeat shutdown after protocol drain. Tests cover real SQLite release,
caller cancellation while releasing, delayed paid receipts, late exceptions
and worker exhaustion. Stage 2 hosted CI remains a qualification gate.

Local verification: 1,337 tests passed with PostgreSQL required, 39 model
contract cases passed serially (collection-time UUIDs differ across workers),
and 17 additional server shutdown cases passed. Compilation and Ruff lint
passed. Bandit reported no findings or scan errors across 11 runtime files.

## Stage 4: Default-Off Composition And Public Admission
**Goal**: Only an explicitly enabled, qualified, authorized caller can dispatch.

**Success Criteria**: One independently authorized effectful tool; standard
rate-limit, governance, hooks, audit, metrics, and replay ownership intact.

**Tests**: `test_skills_runner_integration.py` and `test_skills_runner_admission.py`
under MCP Unified, `test_skill_mcp_integration.py` under Skills integrations,
`test_mcp_runner_approval_postgres.py` under AuthNZ integration, and in-app
prepared-policy, rate-limit and idempotency suites.

**Status**: Complete (2026-12-13). Default-off registration and mounted
enforcement verified locally. No live model calls.

2026-12-13 checkpoint: the gateway's `gateway/profile_runtime.py` evaluates
permission-rule subjects and approval leases. Mounted HTTP and WebSocket
requests instead reach `tool_execution/security.py` and
`adapters/tldw_policy.py`. The host's `mcp_hub_approval_service.py` evaluates
tool policy, not an independent `Skill(skill_name)` decision and lease.
The gateway also continues on absent or unmatched rules. That behavior
does not meet the runner's positive authorization requirement.

- [x] Reserve the disabled YAML entry and `model_execution` status tier.
  Block registration before settings resolution or provider construction.
  Mounted tests verify read-only discovery, serialized status and exact
  tool-not-found responses for single, batch, WebSocket and `/tools/execute`
  calls. Disabled or unqualified entries and environment aliases never
  reach the factory.
- [x] 2026-12-13 review decision: the embedded host resolves active-scope
  MCP Hub policy during each shared preparation, independently checks tool
  and Skill authorization, and requires an active matching Hub lease for
  `ask` before execution or replay. Missing, malformed, unmatched or unavailable
  policy denies execution. Extended proposed ADR-152 with this durable rule.

- [x] First test actual mounted `tools/list` and `tools/call` transport paths
  with a fake port factory. Assert disabled/invalid config creates no port or
  tool; wrong scope, read-only/write denial, missing Skill authorization or
  approval, governance/hook denial, unavailable rate admission, and stale
  prepared calls do not reach provider work. Verify every enabled route
  enforces the existing `skill_name` subject extraction
  (`apps/mcp-unified/src/mcp_unified/profiles/subjects.py`) and independent tool
  authorization. If a direct transport cannot enforce these gates, keep the
  runner unavailable there and stop for review before exposing it.
- [x] In `tldw_Server_API/app/core/MCP_unified/server.py`, validate runner
  selectors and limits before calling
  `MCPRuntimeDependencies.model_completion_port_factory`. Inject the qualified
  port via the typed `ModuleConfig.model_completion_port` field added in Stage 3; no
  service locator or port in YAML. Fail safely if capability, health, or
  factory qualification fails. Log module ID and fixed failure details only,
  not the entry's settings or provider exception payload. Keep other modules'
  registration and tests intact. Supply the current resolver to the loader via
  a host-bound dependency; `lifespan_startup_sequence.py` can publish it after
  MCP initialization. Test missing-at-startup and enforcing-at-capture
  behavior without reordering startup.
- [x] Verify the registered tool sets `write_capable`, `uses_network`, and
  `rate_limit_fail_closed` true,
  `readOnlyHint` false, and explicit write classification for `skills.run`.
  Require positive finite bounded concurrency and zero retries. Reject unknown,
  secret-bearing or fallback settings, booleans, and invalid bounds. Keep
  idempotency controls in the shared protocol configuration.
- [x] Verify denial/success/failure/replay reporting and sanitized logs through
  the normal tool path. Prove same-scope replay with no second dispatch,
  different authenticated active scopes do not share results, same-key
  different arguments conflict, and expected failures are not replayed.
  Existing engine tests continue to cover Redis ambiguity and cache limits;
  assert this runner uses their signed policy, not a separate cache.
- [x] Document opt-in, supported mode, config limits, provider cost and data
  disclosure, shared policy, and successful normalized-output retention in
  `Docs/MCP/Unified/README.md`. Include TTL, Redis/process-local fallback,
  degraded outcomes without redispatch, and sensitivity of output that may
  reproduce input. Do not describe it as durable or exactly once.
- [x] Run the mounted and regression suites and review the real authorization
  and composition path before committing.

Verification: 676 mounted, runner, Hub, HTTP and shared regressions, 89
snapshot tests, 3 gateway Skill cases and 1 isolated PostgreSQL approval
round trip passed. Independent follow-up confirmed all four findings fixed:
active-scope assignment resolution, PostgreSQL parameter types, startup
cleanup and HTTP approval challenges. Ruff lint, compile, configuration and
link checks passed. No new formatting differences or Bandit findings.
Hosted PostgreSQL qualification remains pending.

## Stage 5: Qualify And Review
**Goal**: Verify the changed security and runtime boundaries on one commit.

**Success Criteria**: Task acceptance evidence, independent review findings
resolved, no new touched-scope security or lint findings.

**Tests**: Focused Skills and MCP suites, PostgreSQL isolation, configuration
and docs validation, lint, compile, and Bandit.

**Status**: In Progress

- [x] Run `python -m pytest -q tldw_Server_API/tests/Skills tldw_Server_API/app/core/MCP_unified/tests`
  and the gateway subject/profile tests relevant to the mounted authorization
  surface. Run affected lock and cha-cha checkout regressions; ensure the
  PostgreSQL owner-isolation and checkout tests actually ran where required.
- [x] Run project Ruff lint/format checks on touched Python, compile those
  paths with `python -m compileall -q`, and run `python -m bandit -r` on the
  touched runtime scope with a JSON report outside the worktree. Review
  findings against the base and fix new issues; record real skips or blockers.
  Run the repo's backlog normalization check and `git diff --check`.
- [x] Request an independent security/correctness review of the exact
  implementation range and use CodeRabbit on the PR when available. Verify
  and address findings, then rerun affected checks. Review the full trust path
  from authenticated context through snapshot, checkout, provider, and replay.
  Check that no new nested tool,
  retry/fallback, provider binding, or bypass was introduced.
- [x] Record local evidence in `TASK-2294.3.3`, check criteria only after
  verification, and link the ADR/spec.
- [x] Link [draft PR #5138](https://github.com/rmusser01/tldw_server/pull/5138).
- [ ] Before integration, follow the
  repo's human Change summary gate and require green applicable CI and review.

**Task coverage:** Stage 1 covers #2 and the bounded capture in #4; Stage 2
covers #3/#4, release in #5, and visibility precedence in #9; Stage 3 covers
#5/#7/#9/#10; Stage 4 covers #1/#6/#7/#11; Stage 5 covers #8.

Stage 5 review (2026-12-13): the HTTP execution wrapper forwards replay
keys and discovery resolves the active scope. Evaluation metadata stays on
the outer response. Provider policy refusals are breaker-neutral. Managed
moderation covers both messages and rejects expansion beyond the original
input budget. Diagnostics omit request/client IDs and WebSocket connections
use opaque IDs. Snapshot checkout and SQLite lock waits use the remaining
deadline. PostgreSQL uses transaction-local lock and statement timeouts.
Independent follow-up approved the contention fix after the new test
reproduced a blocked worker. No new architecture decision: proposed
ADR-152 still applies.

Local checks against the reviewed base: 51 changed Python files compiled;
no new Ruff lint or format differences; Bandit scanned 35 runtime files
with zero errors or findings. Operator links, policy example, configuration
defaults and spec agree. The shared moderation suites passed 392 tests;
269 additional model contract, lock, checkout, approval, Hub and HTTP tests
passed with PostgreSQL required.

The full local suite was split by file: 4,512 MCP tests including gateway
profiles and subjects, 675 Skills and runner tests, and 39 serial model
contract tests (included in the 269 above). No skips. Real parser and
language-server dependencies ran from an isolated test directory. PostgreSQL
used the repository fixtures with a loopback service and
`TLDW_TEST_POSTGRES_REQUIRED=1`. After adding transaction-local timeouts,
191 affected database, snapshot and execution tests passed, including the
new PostgreSQL contention case. No paid model calls.

Integration remains open: obtain hosted PostgreSQL evidence for Stage 2
and CodeRabbit review. The requester waived the separate human Change
summary for this draft. Local checks do not replace hosted qualification.

Rebased onto `dev` at `69162789d7`. Retained the newer Hub insert-ID and
RETURNING behavior; no second lookup is needed. Independent review caught
missing session propagation on HTTP execution and a description fallback
that differed between discovery and execution. Tests now use real mounted
path resolution, including unavailable storage. The OpenAPI fingerprint
was refreshed under Python 3.12; the route union is unchanged.
