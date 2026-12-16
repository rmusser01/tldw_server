# Workspace Tool Discovery And Revisions Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development. Verify each part with RED/GREEN before publishing.

**Goal:** Prepare a side-effect-free tool visibility view and stale-state checks for the future Workspace policy preview.
**Architecture:** Discover a bounded snapshot of the server's registered native tool names under the same permission rules as MCP discovery. Obtain Hub and conversation revisions from their owning stores. Compare each observed revision to current owned state; do not combine the stores into an invented transaction or authorization token.
**Tech stack:** Python, MCP registry and security helpers, existing AuthNZ and ChaCha persistence, SQLite/PostgreSQL, pytest.
**Spec:** [Workspace Tool Profile Binding](../../Design/2026-12-01-workspace-tool-profile-binding.md), TASK-13246, following the [source readers](2026-12-02-workspace-tool-policy-source-reads.md).
**ADR check:** [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) governs the live scope and revocation semantics. This slice implements its supporting evidence without activating it.

## Global Constraints

- Do not mount a preview route or enable a binding write, live dispatch, approval consumption, or quota reservation. Keep the reserved Workspace tool-profile field null-only.
- A tool name is a conditional discovery hint, not an execution permission, and a registry snapshot is not proof of current tool definitions. No credentials, policy payload, or hidden names in the discovery result.
- Never trust a request header, client timestamp, caller-supplied version, a snapshot body digest alone, or a stale permission cache. Use a verified principal. Fail closed if an owned revision or current ceiling cannot be established.
- Reuse standard schema versioning and backend fixtures. Verify known legacy writer and update behavior without changing public payloads or enabling mixed-version binding.

## Stage 1: Read-Only Tool Discovery

**Status:** Implemented; 62 scoped tests pass

- [x] Add `ModuleRegistry.snapshot_registered_tool_names()` in `tldw_Server_API/app/core/MCP_unified/modules/registry.py`. Map `(module_id, name)` pairs to their current operational module identities under the registry lock. Do not look up, refresh, or call a module to build this snapshot.
- [x] Add `MCPProtocol.discover_workspace_tools_read_only(context, *, principal_kind, effective_policy, rbac_check) -> tuple[str, ...]` in `tldw_Server_API/app/core/MCP_unified/protocol.py`. Limit the preview to four built-in media/notes search and get names, require explicit verified principal/scope evidence, and recheck registration after awaiting permissions. Share the ordinary `tools/list` allow-rule projection without invoking Hub initialization, the dispatcher, or module adapters. Reject compatibility-only claims and missing policy; return neither definitions nor `canExecute`.
- [x] Cover same-principal discovery, isolated deny/missing/stale cases, replacement under the same name, malformed or padded context rules, and tripwires for refresh, rates, approval, and tool calls. The four scoped catalog, registry, authorization, and allowed-tools suites pass (62 cases).

## Stage 2: MCP Hub Revocation Evidence

**Status:** Implemented; SQLite verified and PostgreSQL qualified in Stage 5

- [x] Add and backfill an eligibility epoch and policy review revision in SQLite AuthNZ v113 and a PostgreSQL schema-owner migration helper. Triggers issue a fresh epoch on insert and on actual active, owner-scope, or path-scope transitions, including transitions from older writers after migration. Only changes to mode or the saved policy document advance the separate review revision. Metadata-only updates leave both tokens current.
- [x] Add typed snapshots to `McpHubRepo`. Read and compare exact current evidence for an active, unlinked personal profile with the verified owner, in the same read as its policy document. Refuse evidence without an initialized pool and the revision schema. The SQLite read opens only an existing file in read-only mode. Preserve ordinary Hub CRUD and the serving connection's SQL guard.
- [x] Cover disable/re-enable, owner/path scope round trips, policy edits, same-value updates, delete/recreate, missing/foreign state, and backend upgrade with official fixtures. The selected Hub SQLite and offline migration boundary checks pass (73 cases).

## Stage 3: Conversation Scope Evidence

**Status:** Implemented; SQLite verified and PostgreSQL qualified in Stage 5

- [x] Add and migrate a private conversation scope epoch in the ChaCha SQLite and PostgreSQL registries. Row triggers advance it only on actual scope, owner, or deletion-state changes (including Sync and foreign-key actions). Reuse the native immutable source incarnation for physical row identity; do not reuse Sync version or receipt history as the scope epoch.
- [x] Add an owner-scoped revision read and comparison in `ConversationStore`. Read the scope pair, source incarnation and epoch from one owned live row, including legacy chats without receipts. Reject malformed scope pairs, open transactions, and missing or disabled revision guards; never substitute a default epoch. Existing Chat admission still owns Workspace membership and authority; Persona and startup receipt semantics are unchanged.
- [x] Cover creation, metadata-only updates, Sync moves away and back at a reused version, liveness transitions, missing or wrong owner, and same-ID recreation, plus upgrade/reopen and startup coverage without activating tool paths. The new cases are parameterized over the official SQLite and PostgreSQL fixtures.
- [x] Verify the selected SQLite/structural suites and Workspace API (197 cases). A committed move is visible even while an older SQLite cursor is open because the revision read uses a dedicated read-only connection for the actual backend's file. See Stage 5 for the subsequent PostgreSQL verification.

## Stage 4: Verification

**Status:** Local evidence recorded; activation pending

- [x] Verify that the active Workspace API keeps `tool_policy_profile_id` null-only: PATCH rejects a non-null value without changing the Workspace; legacy PUT ignores all assistant defaults and preserves the stored defaults.
- [x] Run scoped local tests (332 unique passes, including SQLite migration and persistence), compilation, Ruff and raw touched-scope Bandit. Record exact coverage and open gates in TASK-13246. The isolated PostgreSQL service was unavailable for this initial run; Stage 5 records separate live evidence.
- [x] Independently review the diff and address discovery, scope-transaction, trigger-readiness, and Hub read-only findings. The draft keeps owner-only PostgreSQL migration integration separate from the serving paths.
- Run the Docs/Backlog tests and configured pre-commit checks as part of the draft handoff.

## Stage 5: PostgreSQL Owner Migration And Qualification

**Status:** Owner migration and backend cases verified; activation out of scope

**ADR check:** No new ADR. The operator migration implements [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) without changing serving authority, binding, or dispatch.

- [x] In `AuthNZ/run_migrations.py`, add the opt-in `--mcp-hub-revisions` command. Require an explicit `TLDW_AUTHNZ_MIGRATION_DSN` with a PostgreSQL host, user, and database; never fall back to serving settings. Refuse SQLite migration flags in this mode and keep connection diagnostics free of DSN values. Use one bounded owner connection after ordinary Hub initialization, not a raw serving pool.
- [x] In `AuthNZ/pg_migrations_extra.py`, confirm ownership of the existing public Hub relation and authority to install its trigger before any lock or DDL. Verify the entire revision guard before treating reapplication as a no-op. Repairing an incomplete guard rekeys eligibility; a healthy reapplication leaves revisions alone.
- [x] Exercise the command on an official isolated PostgreSQL 18.6 database: owner backfill, healthy reapplication, real non-owner refusal, explicit target validation, incomplete-guard repair, and refusal to use a shadowed relation. The Hub, ChaCha revision, upgrade, and Workspace lifecycle runs reconcile to 156 distinct live PostgreSQL passes and nine offline CLI or ownership checks. The two skips are inapplicable SQLite parameters of a PostgreSQL-only case, not backend-unavailable skips. A separate 89 SQLite cases passed, including the null-only Workspace defaults contract.
- [x] Document the owner-only command in the PostgreSQL setup guide and record the backend and static evidence in TASK-13246. The command was applied only to disposable test databases. It was not run against a serving database.

## Stage 6: Workspace And Tool Definition Evidence

**Status:** Internal evidence implemented and verified; activation out of scope

**ADR check:** No new ADR. This is dormant, internal evidence for [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md). It does not change how an existing endpoint authorizes access or stores bindings.

- [x] Add official dual-backend cases for owned membership, unpublished and closed Workspaces, archive/reopen, row recreation, old snapshots and migration upgrade. Resolve membership and the explicitly unbound state in one committed read of the personal Workspace row. Do not use resource membership links or shared grants as native owner authority.
- [x] Install ChaCha SQLite v91 and PostgreSQL v97 revision guards. Rotate a private revision on creation and owner/access lifecycle changes, not on unrelated metadata or Persona defaults. Keep the two separate binding fields null-constrained even in storage. Missing, disabled, or incomplete guards and unexpected binding state provide no observation. Implement no mutation method or public field. The reader needs an initialized, stable backend. It uses a read-only SQLite connection or a separate, bounded PostgreSQL checkout with verified scope. It does not pick or bootstrap a replacement backend, use uncommitted caller work, or establish membership for a different conversation scope.
- [x] Publish revision evidence for the four exact built-in tool definitions alongside the existing registry names. Use immutable, process-local revisions derived from the registered definitions and refuse inherited publications in a forked worker. Omit tools whose definition, publication or visibility no longer matches after permission checks. Read only the registry evidence; do not perform on-demand discovery, approval, quota reservation, or dispatch.
- [x] Verify both backends, registry publication races, and the existing nullable API behavior. The PostgreSQL suite and affected final rerun reconcile to 63 distinct live passes; 234 SQLite, Workspace API, structure, and pool cases and 181 MCP catalog and compatibility cases passed. Independent reviews checked stale reads, migration and policy continuity, scope and checkout handling, definition conflicts, and ordinary registry interactions; addressed findings were rechecked. No public preview, binding writes, dispatch, or activation in this slice.
- Run Docs/Backlog and configured pre-commit checks in the draft handoff.

## Stage 7: Internal Read-Only Preview Resolver

**Status:** Internal resolver implemented and verified; preview remains unmounted

**ADR check:** No new ADR. This composes the dormant inputs already specified in [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md), without adding a route, enabling a binding, or granting dispatch authority.

- [x] Re-read the existing owned conversation's scope and saved assistant together. Read the current unbound Workspace revision and, for a saved Persona, the current active owner-scoped rule rows and stored versions through committed reads. Refuse unavailable evidence, foreign state, stale scope, and disabled or unavailable saved Personas rather than falling back to plain Assistant.
- [x] Read the effective Hub ceiling without bootstrapping or dispatch. Revalidate only the personal user's claimed org and team memberships in the Hub read-only transaction, preserving active scope precedence. Reject malformed policy data and include linked approval posture in the comparison without looking up or consuming decisions. An optional active owned Hub profile is a hypothetical restriction, not a saved binding, grant, or substitute for the ceiling.
- [x] Use the bounded native MCP catalog and the pure narrowing evaluator. Expose only visible tool names and redacted posture. Unknown arguments, approval conditions, and live limits remain conditional. Recheck scope, Workspace, Hub/Persona inputs and visible definitions; fail closed on observed changes. Distinguish observed definition changes from an empty visible catalog. The result is an observation, not a cross-store transaction or portable authorization.
- [x] Cover both backends and stale authority, policy and registration changes, redaction, and no-effect paths using isolated tests. The broad SQLite and compatibility run passed 302 cases. The live PostgreSQL run and final affected rerun reconcile to 81 distinct passes. The 87 workflow contract cases passed, including registration in the existing `chacha-content-persona` shard. Compilation, Ruff and raw touched-scope Bandit checks show no new production findings. Record the evidence under TASK-13246.
- Run Docs/Backlog and configured pre-commit checks for the draft handoff.

## Stage 8: Trusted Preview Caller And Read-Only Permissions

**Status:** Internal caller verified; preview remains unmounted

**ADR check:** No new ADR. This continues [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) without changing how HTTP authenticates or exposing any new operation.

- [x] Add an unmounted helper in `api/v1/API_Deps/workspace_tool_preview.py`. Require request-local evidence from canonical AuthNZ verification of an unscoped personal access token, and the matching authenticated principal and content scope. The evidence is set in `core/AuthNZ/User_DB_Handling.py` after verification; it does not change ordinary authentication decisions. Take a conversation ID, not a supplied owner, Workspace, revision, or authorization callback. Read the owned committed conversation scope with the initialized ChaCha store. Test rejection before policy reads and use the real owned-store path for an accepted request.
- [x] Share the ordinary MCP RBAC precedence in `core/MCP_unified/auth/authnz_rbac.py`. In `core/MCP_unified/auth/workspace_preview_rbac.py` open an initialized, read-only AuthNZ snapshot for one catalog pass; require a current active account and bind permission checks to its exact owner, the native preview modules, and their four tool names. Expired overrides cannot expose more permissive fallbacks, and malformed selected overrides are unavailable. Verify explicit and wildcard overrides, roles, outage, identity mismatch, and update visibility across fresh snapshots on both backends. Do not bootstrap, mutate RBAC, or dispatch.
- [x] In `core/Workspaces/tool_policy_preview.py`, take a separate permission snapshot per catalog pass and reread Hub policy after the second pass. Offload committed ChaCha reads with `run_in_threadpool`, checking the initialized backend and caller transaction state before and after the worker and rechecking in the worker. For a shared PostgreSQL backend, require an already-pinned idle ChaCha operation and use a separate read checkout; refuse a legacy thread-local pin before scheduling. Check cancellation after the worker and tool publication after the final committed read. No network or execution adapter is used for discovery.
- [x] Verify the caller and adapter with the existing SQLite and live PostgreSQL fixtures, neighboring guard suites, and raw touched Python static checks. The broad runs and final affected reruns reconcile to 321 distinct SQLite and compatibility cases and 75 distinct live PostgreSQL cases. Shared pin, caller-transaction, signed-JWT scope handoff, late policy change, failed-read cancellation, and native binding-disabled regressions are covered. Compilation, Ruff, raw Bandit, and shard coverage introduce no new production findings or unassigned suites. Record evidence under TASK-13246.
- Run Docs/Backlog and configured pre-commit checks for the draft handoff. Do not change routes, flags, binding storage, or live dispatch.

## Stage 9: Unmounted HTTP Adapter

**Status:** Adapter implemented; production exposure remains out of scope

**ADR check:** No new ADR. The unmounted adapter continues the read-only contract in [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md); it adds neither a public API nor new authority.

- [x] Require one bearer and the exact request-local proof from canonical verification of that bearer and its unscoped principal. Check a strict maintenance snapshot before reading the body. Do not fall back to an API key or session cookie or invoke a lazy auth provider. A future mount must order bearer selection and verification before calling this adapter.
- [x] Accept a bounded JSON POST with `conversation_id` and an optional strict positive 32-bit `candidate_profile_id`. Do not accept an owner, Workspace, assistant, revision, or permission override. Return only the visible name, conditional or denied posture, cap, and confirmation requirement. Separate successful empty results from generic unavailable results, and never include request content or storage details in errors. Every adapter response is `no-store`.
- [x] Use only published app services and the verified owner's existing ChaCha instance. Discover no new stores. Use committed read-only probes for essential revision storage, RBAC schema, and required trigger presence without using a requested resource ID. Require candidate revision storage only when a candidate is requested. A known unready store, unpublished catalog, or revision deadline is `503`; the resolver's other unresolved results remain generic `404`. Queued workers recheck publication before reading and use a checked backend without the caller's checkout. An in-flight read still owns its worker slot after the caller times out. The existing guarded resource reads still decide visibility.
- [x] Verify 323 SQLite and compatibility cases, 11 focused live PostgreSQL cases, and 309 Docs, CI, and auth-boundary cases. Preserve the binding-disabled regression, bytecode-free compilation, and raw touched-scope Bandit evidence. Independent review and re-review checked bearer proof, maintenance, schema readiness, shutdown, and checkout lifetime. These checks do not exercise real router order, serving-role migration, or activation.

## Stage 10: Deployed-Stack Prerequisites

**Status:** Verification on the locally assembled stack and disposable databases only; route exposure remains blocked.

**ADR check:** No new ADR. These tests characterize the unmounted implementation under [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md); they make no production behavior or deployment changes.

- **Auth and middleware:** The assembled app places request ID and drain admission before the ChaCha operation, then Resource Governance ingress when enabled. It does not mount the preview. The in-process ASGI probe shows that governance's JWT identity is not canonical authorization: the adapter rejects it before reading the body, then admits the same bearer only after canonical verification records the matching proof and content scope. For an API-key request, the normal deferred key lookup can run before the adapter rejects it. Deferring usage does not prevent the lookup. Before mounting, arrange bearer-only credential selection before any generic key/session resolution on this path, without bypassing governance, maintenance, or drain admission.
- **Per-worker readiness:** The warm fixture serves an owned chat. A fresh process with the same test database files, initialized AuthNZ, and a published test registry returns 503 and leaves its owner cache empty. After an explicit test-only warm-up, the same process returns 200. Production startup schedules only single-user ChaCha warm-up; multi-user startup does not prepare every owner, and MCP publication may be deferred. Identify how the receiving worker establishes current owner and registry readiness without preview-triggered initialization. Global health, worker count, and another worker's warm cache do not prove that readiness.
- **Shared PostgreSQL:** The ChaCha middleware opens the operation without acquiring a connection. On disposable PostgreSQL, no pin, an active caller transaction, a one-slot pool, and a saturated two-slot pool all return 503. With an idle operation pin and a spare checkout, the adapter returns 200 using a distinct reader; it recovers after saturation clears. The test-only pin is not a production acquisition path. Before exposure, verify an already-initialized idle pin and a separate bounded read checkout under the real serving role and expected concurrency. Do not infer that a two-slot pool is sufficient for a deployment.
- **Verification:** 148 SQLite, auth, middleware, and startup cases passed. The live PostgreSQL preview file passed 48 cases; the focused review rerun passed eight of those cases, including a driver-open transaction and the bounded checkout failure under saturation. The Docs and CI contract run passed 305 cases. No serving workers or databases were contacted, and no route, binding, or dispatch was activated.

## Stage 11: Bearer-Only Ingress

**Status:** Internal ordering implemented; no path declaration or route is installed by the app.

**ADR check:** No new ADR. This prepares the unmounted caller under [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) and retains the ingress rules of [ADR-018](../../ADR/018-resource-governance-endpoint-policy-and-route-map.md). Ordinary cookie-compatible routes retain their existing behavior.

- A future server-side registration must reserve one fixed path without a trailing slash, used only by this adapter. After drain admission, the outer app classifies the effective ASGI path once, including trailing-slash redirect aliases. No header or credential can select the mode. A child app cannot reclassify the request after outer ingress, and the unmounted handler requires the same app's classification for the incoming path.
- On that path, Resource Governance selects policy by the canonical declared path, including under a deployment prefix or slash alias. If the installed middleware cannot resolve a policy, the request is unavailable. With a policy, normal reserve/commit, rate denial, and configured governor outage behavior remain in effect. The signature-verified access-token subject and tenant claims provide quota identity when supported, otherwise the trusted client IP is used. There is no API-key or browser-session resolution or cache reuse. Virtual-key preflight has no applicable key; CSRF still validates requests that require it without authenticating a cookie for user binding.
- The unmounted handler accepts one canonical compact JWT and uses canonical AuthNZ only with current multi-user configuration and a verifier initialized with multi-user signing authority. Single-user credentials, including an obsolete cached single-user verifier, do not qualify. JWT revocation, current membership, account state, and the adapter's unscoped personal proof still apply. Strict maintenance runs before body or preview resource reads. Account lock and session replacement retain their public status and code without exposing underlying verifier details.
- **Verification:** 364 local regressions and 305 Docs/CI contracts passed after the review refinements. Coverage includes one quota policy for prefixed and slash forms, unresolved policy, child-app refusal, unsupported and ambiguous credentials, revocation, signer provenance, CSRF, maintenance, drain, and ordinary fallback behavior. The app assembly registers neither a preview route nor a path declaration. No serving process was contacted; Stage 10's live PostgreSQL evidence was not rerun.

## Stage 12: Receiving-Worker Readiness

**Status:** Verified in a fresh local process with disposable SQLite. No production code or route registration changed.

**ADR check:** No new ADR. The probe verifies the process-local readiness prerequisite for the unmounted adapter under [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md).

- **Owner store:** A warm parent and existing database files do not make the receiving process ready. A locally published registry plus another owner's cached store returns `503`. The test warms the requested owner's store explicitly, outside the preview.
- **Registry:** With the owner store warm, a missing server or an uninitialized server publication returns `503`. A locally registered native Media module with a published definition lets the adapter return the permitted `media.search` posture. Signaling shutdown makes the adapter return `503` again. The test supplies the server lifecycle state and stubs the Media module's startup, health, and shutdown I/O.
- **Read-only boundary:** The probe checks that preview does not construct or warm a store, initialize MCP, register or refresh modules, or dispatch tools. Unready requests do not reach Hub or conversation readiness reads. This does not verify production prewarming, routing across serving workers, the live PostgreSQL path, or capacity under load.

## Stage 13: Shared PostgreSQL Serving Prerequisites

**Status:** Verified with a direct non-owner login on disposable PostgreSQL. The configured serving deployment has not been verified.

**ADR check:** No new ADR. [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) still governs checkout ownership. This verifies the read-only prerequisite for [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md).

- **Existing idle pin:** An unpinned ChaCha operation cannot run the revision read. Explicit test setup acquires the pin through the shared ChaCha path before the read. It stays the same connection and remains outside a transaction. Opening the HTTP operation does not itself acquire that pin.
- **Separate bounded checkout:** The reader uses a different PostgreSQL backend PID under the same direct non-owner login and effective role, verifies owner scope with row security on, and reads the real Workspace readiness guards in a read-only transaction. It requests a one-second checkout timeout and sets a one-second statement timeout. With both connections already checked out, the read fails and recovers after one is returned.
- **Before exposure:** In an approved serving worker, verify that the same request already owns the idle pin before preview, and that its configured role and pool can supply the separate bounded reader at expected concurrency. A separate database session, a global idle session count, or an isolated two-slot test does not establish this. Do not use preview to create the pin, use the migration login as a substitute, or force pool saturation on a serving deployment.

## Stage 14: Request Pin Source

**Status:** The unmounted preview call path has no pin source. Configured-role mechanics were verified on disposable PostgreSQL, not on a deployed worker.

**ADR check:** No new ADR. [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) still governs checkout ownership; preview remains dormant under [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md).

- `ChaChaOperationMiddleware` opens an independent operation but checks out nothing. Startup and cached-store health probes do not donate a connection to this request. Canonical bearer authentication resolves AuthNZ state, and the unmounted adapter only looks up the published owner handle and checks for an idle pin. None of these steps attaches a ChaCha connection to the request. Even with warm services, the adapter returns `503` before Hub readiness if the pin is absent.
- An ordinary Workspace list queries the content backend through `CharactersRAGDB.execute_query`. Its first ordinary checkout attaches the connection to the same operation; the completed read ends its own transaction and leaves the pin idle. A read in another request cannot provide that pin.
- The regression selects the disposable non-owner login through `TLDW_CONTENT_PG_DSN` and the real content backend loader, rather than substituting a backend. With a pin acquired by the actual Workspace list read, PostgreSQL confirms the same login and effective role on both sessions and a different backend PID for the read-only, one-second-bounded checkout. The test does not qualify any deployment's configured role, pool capacity, or same-request ingress wiring.

## Stage 15: Unmounted PostgreSQL Pin Preparation

**Status:** Implemented and verified locally. The preview remains unmounted; binding writes and live dispatch remain off.

**ADR check:** No new ADR. A request-local preparation step follows [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) without changing shared middleware or the preview authority in [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md).

- [x] Add unmounted HTTP tests for overlapping requests, cancellation after checkout starts, and authority or pool withdrawal during preparation. The initial overlap and cancellation cases returned `503` without reaching checkout before the implementation. Cover single-pass body validation and preserve the direct adapter's no-acquisition contract.
- [x] Share the verified input path in `workspace_tool_preview.py`. Explicitly prepare only at the authenticated ingress, after maintenance and body validation. Reuse an already-valid idle connection; do not replace a borrowed or active one.
- [x] Add the non-initializing lease in ChaCha. Admit only one new pin per process, use a one-second pool checkout and a three-second preparation wait, and keep admission until the original pool returns or discards the connection off-loop, even if the request loop stops. Verify scope on the configured login before attaching it to the still-open request operation. Reject an unpublished backend or a closed or replaced pool rather than starting another read on it. The separate revision reader stays unchanged, with an overall ten-second wait for the authenticated ingress after bearer verification.
- [x] Verify on disposable backends. All 13 focused PostgreSQL cases passed, including cancellation, timeout, overlap during preparation and return, backend withdrawal before and after handoff, and a separate read-only checkout under the configured non-owner login. All 116 SQLite, auth, and middleware cases passed, including the unmounted-route checks. Compilation, scoped Ruff and Bandit comparisons, and independent re-review found no new production issue in this change. This does not qualify a serving deployment.

## Stage 16: Signed Request Through Assembled Middleware

**Status:** Combined local probe and neighboring regressions passed. No deployment was contacted.

**ADR check:** No new ADR. This verifies the dormant path under [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md), with checkout ownership governed by [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) and existing ingress policy resolution unchanged.

- [x] Use the middleware configured by `app.main` in an in-process ASGI probe with no registered route or listening socket. Assert drain and unavailable governance stop the request before the internal handler, and that API-key-only and maintenance requests do not take a content checkout.
- [x] Send a signed bearer through canonical verification and real fixture user and membership reads. Use separate disposable AuthNZ/Hub and ChaCha databases. The same request starts without a pin, attaches its own idle pin, and returns the allowed preview using a distinct read-only PostgreSQL checkout under the configured non-owner login and effective role. Check the one-second checkout bound and the reader's effective one-second PostgreSQL statement timeout. Wait for cleanup and require a second signed request to prepare its own pin. The probe uses a local memory governor, test-published registry and warm owner store, and controlled session-revocation and baseline-role answers; it does not establish serving-worker startup or real role, policy, and pool configuration.
- [x] Verify 14 focused disposable PostgreSQL cases, including existing cancellation, overlap, and pool-withdrawal checks, and 116 SQLite, auth, and middleware cases. The strengthened combined probe passed its focused follow-up run and is not counted twice. This is a test-only change. The preview route, binding writes, and live dispatch remain off.
- [x] Exercise cancellation and overlap through the assembled middleware, not just the direct adapter. While the first signed request is paused after the physical checkout, cancel it and require an overlapping request to return `503` without attempting another checkout or reading Hub. In a separate case, pause a real read-only transaction after pin attachment: overlap still returns `503`, and cancellation returns the pin while the reader retains its own checkout until it finishes. Require cancellation to reach the original adapter, wait for each started lease and reader, and verify a fresh signed request succeeds after cleanup. The three assembled-stack PostgreSQL cases passed. This is in-process ASGI task cancellation, not a deployed client disconnect.

### Loopback Transport And Pool Follow-up

- No staging server exists for this workstream as of 2026-12-03; the requester confirmed the deployment is not in place. The hosted staging plan's example URLs and the repository's publishing environments are not serving targets.
- In a disposable lab, a neutral loopback handler used the assembled middleware and internal checkout helpers with Uvicorn 0.35.0 over HTTP/1.1. A real TCP close produced `http.disconnect`, but did not cancel the handler before the controlled database work was released. The handler did not mount or call the preview adapter or expose preview data.
- During that interval, the pin and its distinct read-only reader used both slots of the two-slot PostgreSQL pool under the configured non-owner role. A third checkout timed out in 1.005 seconds in this run. Both slots recovered when the work finished. This measured local occupancy and recovery, not staging pool capacity, proxy behavior, or a deployed timeout guarantee. No preview route, binding writes, or live dispatch were enabled.

## Stage 17: Post-Body Disconnect Handling

**Status:** Implemented and verified locally. The preview route, binding writes, and live dispatch remain off.

**ADR check:** No new ADR. This keeps [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) checkout ownership and [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) unchanged.

- [x] Add regressions for a buffered disconnect and for ASGI `http.disconnect` during lease acquisition and an active reader. Cover a ready checkout racing disconnect and a simultaneous independent cancellation or deadline. Use the existing unmounted probes and disposable databases.
- [x] Start one scoped receive watcher after the verified ingress has consumed and validated the body. Stop only the preview work on disconnect and use the existing `ClientDisconnect` handling. Reject attachment once the watcher reports a stop or the caller cancels, even if the checkout completed. The direct verified helper, caller cancellation, and deadlines keep their existing behavior.
- [x] All 18 focused disposable PostgreSQL cases passed. With the assembled middleware and non-owner login, a disconnect prevents a pending lease from attaching, the operation returns its pin without returning or discarding the active reader's checkout, and the reader finishes and returns that checkout from its own worker. An overlapping request makes no extra checkout attempt; a fresh request succeeds after cleanup.
- [x] All 123 SQLite, AuthNZ, and middleware cases and 17 Docs and Backlog guards passed. Compilation, Ruff, and the raw Bandit comparison found no new production issue. A separate neutral loopback probe used the adapter's watcher with a real TCP close over HTTP/1.1. It recovered the pin while the reader was still active and recovered both slots after the reader finished. This does not qualify a deployed proxy or a serving worker's pool capacity.

### Superpowers Review Follow-up

- [x] Normalize known post-body receive failures through the assembled middleware, including wrapped disconnect and malformed frames. Preserve mixed groups with unexpected exceptions and keep caller cancellation independent.
- [x] Signal stopped ingress to queued revision workers before admission. Do not interrupt a read that has already entered its transaction or return its checkout from the request task.
- [x] Exercise real prepared PostgreSQL leases after observed disconnect and caller cancellation. Check that no attachment is attempted, that the original pool gets the pin back, and that the active reader's guarded query actually succeeds before its own checkin.
- [x] Verify 127 SQLite, AuthNZ, and middleware cases and 20 focused live PostgreSQL cases. The two prepared-lease cases passed their repeat with the final handoff-decision assertion and are not counted twice. The neutral TCP-close probe still recovered the pin before the active reader returned its own checkout. Compilation, Ruff, and raw Bandit found no new production issue. The review does not change the exposure prerequisites below.

## Dev Integration (2026-12-10)

- The replay preserves Dev's earlier migration steps and adds AuthNZ SQLite v113, ChaCha SQLite v90/v91, and ChaCha PostgreSQL v96/v97. The lower versions in earlier TASK-13246 notes describe the original draft. Upgrade tests cover the historical, pre-preview Dev, and scope-only schemas, not databases that applied the superseded draft's migration numbers.
- The ordinary MCP permission reader and the preview snapshot keep separate adapters. The compatibility, middleware, migration-structure, and workflow selection passed 410 cases. A separate preview, Hub migration, and non-owner runtime selection passed 315 of 316 cases with disposable SQLite and PostgreSQL 18 fixtures, including the AuthNZ rerun with its own test database. The remaining document-store test reproduced the same 30-second checkout timeout on Dev: its two ChaCha handles occupy a two-slot pool before an independent third checkout.
- The Docs and Backlog selection passed 226 checks. Three failures reproduced on Dev with identical diagnostics: two checks for stale published mirrors and one strict build with ten broken-link warnings. These failures were not changed or waived. Superpowers independently reviewed the replay. No serving deployment was contacted or qualified.

### Post-Merge Verification (2026-12-10)

[#4042](https://github.com/rmusser01/tldw_server/pull/4042) merged into dev as [`5dc32728de`](https://github.com/rmusser01/tldw_server/commit/5dc32728de8b5c2685ee5ec033b2e18a280712b0). The merge tree matched the reviewed head `250e7e3087`; its [Required Checks](https://github.com/rmusser01/tldw_server/actions/runs/48596588092) and [queue-started trusted license audit](https://github.com/rmusser01/tldw_server/actions/runs/48608604523) passed. This delivers the unmounted adapter, not a serving rollout.

The non-owner document-store test reproduced its checkout timeout on that merge. The test now releases its two ChaCha checkouts before running the direct, empty-owner RLS checks, then tests owner deletion in a new operation. The fixture still owns the same two-slot pool and real non-owner role. All 14 focused PostgreSQL cases passed, including the independent preview reader and schema-drift cases. No production, migration, permission, or gate changes; ADR required: no. [ADR-080](../../ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) still governs checkout ownership and [ADR-121](../../ADR/121-workspace-tool-profile-admission.md) remains Proposed.

The original five-suite selection covered the same 316 cases. In a three-worker run against one disposable PostgreSQL 18 cluster, 313 passed with teardown and three test bodies passed but hit PostgreSQL's shared lock-table limit during restricted-role teardown. Those exact three passed serially on a fresh disposable cluster without raising the lock limits. Across the runs all 316 cases passed; this is not a clean parallel verification or evidence about a serving pool.

## Before Exposing Preview

- Plan the operator rollout for the actual AuthNZ database. Do not treat a historical database restore or a period without revision triggers as covered by a successful comparison.
- Keep the resolver, trusted caller, and HTTP adapter internal. Before any separately approved mount, verify that the reserved path and redirects belong only to this handler and have explicit governance policy coverage. On the actual serving stack, establish owner-store and registry readiness without preview-triggered initialization and verify the Stage 13 PostgreSQL prerequisites. Do not treat separate reads as atomic or move process-local tool evidence across workers. A conditional registry name or matching revision never grants permission to bind or dispatch.
- Before mounting, observe the Stage 15 preflight attaching its idle pin to the same authorized request inside an approved serving worker. Verify that the configured role and pool can also provide the separate bounded reader at expected concurrency. Do not infer ownership from a global idle session count or use an unrelated request to hold the pin.
- Once an approved staging target exists, identify it by deployment or access-profile name without sharing credentials. In the receiving worker, verify that normal startup or operator warm-up publishes the owner store and registry, the intended policy resolves explicitly for the reserved path and aliases, and the request-local pin and spare use that worker's configured role. Observe bounded pool wait and checkin with the ordinary workload present. Verify how a client disconnect reaches the handler through the actual proxy and server, and prove the intended cancellation and cleanup behavior; receipt of `http.disconnect` alone is not task cancellation. Do not point the database-creating test fixtures at a serving database, deliberately exhaust a serving pool, or enable the route for diagnosis.
