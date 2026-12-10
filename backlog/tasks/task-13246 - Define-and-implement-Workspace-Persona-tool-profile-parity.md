---
id: TASK-13246
title: Define and implement Workspace Persona tool-profile parity
status: In Progress
assignee: []
created_date: 2026-09-13 18:15
updated_date: 2026-09-13 18:22
labels:
- persona
- workspaces
- parity
dependencies:
- TASK-13245.8
- TASK-13245.10
references:
- https://github.com/rmusser01/tldw_server/issues/1922
- Docs/Design/2026-12-01-workspace-tool-profile-binding.md
- Docs/ADR/121-workspace-tool-profile-admission.md
documentation:
- Docs/superpowers/plans/2026-09-13-persona-workspace-parity-implementation-plan.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reconcile Chatbook string/local permission profiles with MCP Hub-owned server profiles and authorization. Finalize the focused contract under issue 1922 before enabling non-null Workspace references; implement narrowing-only enforcement and revocation tests. Issue 2950 Stage 3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Implement the linked stage contract with focused regression coverage and recorded verification; do not claim completion from documentation alone.
- [ ] #2 Approve the server MCP Hub binding contract before activation; validate owner/profile authority and prove deny, ask, cap, and revocation enforcement on affected tool paths.
<!-- AC:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [ ] #1 Acceptance criteria completed
- [ ] #2 Tests or verification recorded
- [ ] #3 Documentation updated when relevant
- [ ] #4 Bandit run for touched code when applicable or document non-code/environment skip
- [ ] #5 Final summary added
- [ ] #6 Known skips or blockers documented
<!-- DOD:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
## Binding contract draft (2026-12-01)

Compared Chatbook dev b6af34c6f14b47b3b315a9c203ad9334fbcd57a8 with server dev 2c2b659ce8fb06acff592fcd2d7da918c6dc50d9. Console ships local binding and provisioning. Server chat has owned conversation scope but does not yet enforce a Workspace-bound Hub profile at dispatch. The design proposes same-owner Hub profiles, an independent Workspace restriction, and current-policy revalidation. Approval and runtime verification are open. The delivered Stage 2 subtasks replace dependency on closing the parent, which needs Stage 4 provisioning acceptance.

ADR required: yes. Proposed ADR path: Docs/ADR/121-workspace-tool-profile-admission.md. The binding creates a durable persistence and admission rule.
## Read-only evaluator slice (2026-12-01)

Implemented and locally verified the side-effect-free tool constraint calculation in [the evaluator plan](../../Docs/superpowers/plans/2026-12-01-workspace-tool-policy-evaluator.md). It preserves upper deny/ask, rejects malformed or unsupported profile data, and carries the tightest Persona call cap without consuming it. The initial RED was 37 expected missing-evaluator failures. A later malformed-name RED caught an ignored deny. GREEN: 50 tests, including 38 new cases and four existing Live regressions. Ruff, formatting and bytecode-free compilation pass. Raw Bandit on both Python files found 34 test-only B101 assertions, zero production findings and zero scan errors.

ADR-121 remains Proposed. Strict owner-scoped profile lookup, revision evidence, preview, binding writes and dispatch are not enabled. Acceptance and DoD remain open.
### Independent review follow-up

Covered conditional posture with a mandatory confirmation, complete saved rule fields, alias-only matching, and valid skill selectors outside the MCP grammar. The re-review found no remaining issue. Final focused run: 59 passed, including 47 new evaluator cases and four existing Persona Live cases. Ruff, focused MyPy, bytecode-free compilation, and raw Bandit were rerun. Bandit reported 37 test assertions, no production findings, and no scan errors. The next slice still needs strict owner-scoped Hub and Persona reads, current revision evidence, and a caller inventory that supplies all aliases and one count per canonical tool.
## Strict policy source reads (2026-12-02)

Added a same-owner active Hub profile document read and an active owned Persona-rule read. The new paths distinguish unavailable, malformed, ambiguous, and genuinely empty policy. They do not change the current Workspace schema, legacy readers, tool dispatch, or approval and quota behavior. See [the source-read plan](../../Docs/superpowers/plans/2026-12-02-workspace-tool-policy-source-reads.md).

RED: 10 Hub and 11 selected Persona cases failed at the missing readers. Final combined SQLite selection: 111 passed, 28 deselected, no failures. The PostgreSQL variant was not run because the previously used loopback test service refused the bounded probe. Bytecode-free compilation passed. Full touched-scope Ruff retained six inherited diagnostics with no new findings. Raw Bandit comparison found 25 additional test assertions and no new production findings or scan errors.

ADR-121 remains Proposed. Preview stays unmounted until trusted caller-visible discovery and non-reused revision evidence are verified. No activation or Stage 3 completion is claimed.
### Independent source-read review follow-up

The exponent-overflow regression reproduced a non-finite decoded value and now passes. The Persona tombstone test independently proves that a deleted profile is refused even if it is marked active. The join uses the matched Persona identity as its presence marker. Re-review found no remaining issue. Final combined SQLite selection: 113 passed, 28 outside the selection. Fresh raw Bandit comparison: 27 additional test assertions, no new production findings or scan errors. PostgreSQL and public preview remain unverified and off.
## Read-only discovery and revision checks (2026-12-02)

Added an internal, conditional name view for four built-in media/note search and get tools. It requires explicit verified scope and current Hub/RBAC inputs, and rechecks registration after permissions await. It does not call ordinary MCP enumeration, providers, or dispatch. See [the discovery and revision plan](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md).

Hub snapshots separate eligibility epochs from policy review revisions. Disable/re-enable, owner/path re-scope, and same-ID recreation stale old evidence. Policy edits stale review without resetting eligibility. ChaCha snapshots pair the owned live conversation's incarnation with a scope epoch, independent of Sync version or startup receipts. Moves away and back, owner changes and trash/restore invalidate old evidence. Open transactions or missing/disabled scope guards cannot supply current evidence.

Verification: 59 MCP discovery and compatibility, 69 Hub SQLite, and 195 ChaCha, schema-structure and Workspace cases passed. The active Workspace API still does not store a non-null binding. Compilation passed; Ruff has no new diagnostics against the stack base; raw touched-scope Bandit added test assertions only and reported no scan errors.

ADR-121 remains Proposed. Live PostgreSQL verification and authorized Hub schema-owner deployment integration remain open. A public preview still needs authoritative membership, binding and tool-definition revisions. No preview endpoint, binding writes, live dispatch, approval consumption or quota reservation is enabled. Acceptance and DoD remain open.
### Final stale-state review follow-up

Discovery now rejects malformed context allowlists and omits tools whose module instance was replaced during the permission check. ChaCha reads committed SQLite state from a fresh read-only connection, even when the caller still has an older cursor. The open-cursor regression failed before that change and passes afterward. Final local selection: 326 passed (61 MCP, 69 Hub, 196 ChaCha/Workspace). No activation or PostgreSQL rollout is claimed.
The closing recheck also rejects padded MCP scopes and reads from the actual configured SQLite backend when an injected backend differs from the wrapper path. Both regressions failed before the fixes and now pass. The PostgreSQL Hub helper requires the intended public relation before DDL, and the new reader refuses shadowed relations. Final verified local scope: 332 unique passes (62 MCP, 73 Hub, 197 ChaCha/Workspace); raw Bandit adds 180 test assertions only. Live PostgreSQL and deployment wiring remain open.
### 2026-12-02 Hub Owner Migration Verification

Draft [PR #4042](https://github.com/rmusser01/tldw_server/pull/4042) now has an offline, opt-in Hub migration command. It validates an explicit PostgreSQL migration DSN without a serving-configuration fallback, then verifies authority over the intended public Hub relation and its trigger function before locks or DDL. A healthy rerun preserves existing revisions; repairing an incomplete guard invalidates old eligibility evidence. Neither behavior establishes continuity across a restore or missing-guard interval.

Official isolated PostgreSQL 18.6 fixtures verified 156 distinct live cases across Hub revocation and upgrade, ChaCha conversation scope, and Workspace startup and lifecycle. Two inapplicable SQLite parameters of a PostgreSQL-only concurrency case skipped; no PostgreSQL variant skipped for an unavailable backend. Nine additional offline migration CLI and ownership checks and 89 SQLite cases passed, including the null-only Workspace field. Compilation and Ruff passed; the raw touched-scope Bandit delta was 14 test-only B101 assertions, with no scan errors or production findings.

The PostgreSQL setup guide documents the operator path. Deployment to an actual serving database remains open. ADR-121 remains Proposed; no new ADR is required. Membership, binding and tool-definition evidence are still required before preview exposure. No preview route, binding writes, live dispatch, approval consumption, or quota reservation was enabled. Acceptance and DoD remain open.
### 2026-12-02 Read-Only Preview Prerequisites

Added internal evidence for the verified personal Workspace owner and the explicitly unbound state in one committed row read. Archived, deleted, hidden, closed, foreign or malformed rows are unavailable. SQLite v88 and PostgreSQL v94 keep both private binding fields null-constrained. A private revision changes on owner and lifecycle transitions and same-ID recreation; ordinary metadata and Persona defaults do not change it. The reader rejects missing or incomplete guards and does not select or initialize a backend. PostgreSQL uses a bounded separate read-only checkout with verified scope.

The internal MCP discovery helper attests only currently visible definitions of the four built-in media and notes get/search tools. Revisions cover the full published definition and its process-local lifetime; stale publications are omitted after permission checks without calling a tool. Refresh, fallback, replacement, and fork regressions preserve ordinary MCP behavior without copying a revision across workers.

Verification reconciled 63 distinct live PostgreSQL cases (including the final guard regression, restricted role, one-slot pool, and policy preservation on upgrade), 234 SQLite, Workspace API, schema and pool cases, and 181 MCP catalog and compatibility cases. Independent review findings were addressed and rechecked. Bytecode-free compilation passed, Ruff added no diagnostics, and raw touched-scope Bandit added test assertions only with zero scan errors. Shard coverage has no new uncovered files.

No new ADR is needed; ADR-121 remains Proposed. The preview route, binding writes, live dispatch, approval use and quota reservation stay off. No serving database was migrated. Before exposure, compose these reads with the authenticated scope and current Hub/Persona policy without treating stores as one transaction or using a revision as an authorization grant. Acceptance and DoD remain open.
### 2026-12-02 Internal Read-Only Preview Resolver

The dormant resolver rechecks the owned conversation scope and saved assistant, the unbound Workspace revision, current Persona rules, and permitted native tool definitions. It reads current Hub policy and a hypothetical same-owner restriction from read-only snapshots. Verified org and team claims are rechecked without expanding scope or changing active scope precedence. An unreadable policy, a dangling effective approval link, or observed drift makes the preview unavailable. Only caller-visible names, conditional or denied posture, cap, and confirmation are returned. Separate observations are not a distributed transaction or a later execution grant.

Verification: 302 SQLite and compatibility cases; 81 distinct live PostgreSQL cases (72 broad and 33 final affected; 24 overlap), with the real Hub and Persona composition covered on both backends; 87 required-workflow contracts. The suite is assigned to the existing Workspace/Persona shard. Bytecode-free compilation passed, Ruff added no diagnostics, and raw touched-scope Bandit added only test assertions with zero scan errors. The shard guard has no new uncovered files.

See [Stage 7 of the discovery and revision plan](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md). No new ADR is required; ADR-121 remains Proposed. No preview route, binding write, approval consumption, quota reservation, or live dispatch is enabled. No serving database was migrated. Before exposing a route, review the trusted principal adapter, read-only permission checks and request scheduling. Acceptance and DoD remain open.
### 2026-12-02 Trusted Preview Caller And Read-Only Permissions

The unmounted caller accepts only request-local proof from normal AuthNZ verification of an unscoped, non-impersonated personal access token and matching current content scope. The proof is detached from mutable request claims and does not change existing authentication decisions. The caller takes a conversation ID and derives the owner and Workspace from current committed state. It never accepts a caller-provided revision or permission callback.

Each catalog pass uses a fresh guarded AuthNZ permission snapshot for the active owner and the native media/notes get and search tools, with no bootstrap or dispatch. The adapter shares ordinary MCP precedence; preview alone refuses malformed or expired selected overrides rather than widening access. Hub policy is reread after the second pass. Committed ChaCha reads run off the request loop after checking the initialized backend and caller transaction, without borrowing the caller checkout. Shared PostgreSQL requires an existing idle operation-owned pin. Cancellation propagates after a successful or failed worker read, and tool publication is checked again after the final database read. These are point-in-time observations, not one transaction or an execution grant.

Verification: 321 distinct SQLite and compatibility passes (320 broad, five final, four overlap) and 75 distinct live PostgreSQL passes (74 broad, six final, five overlap). The broad and final runs had no backend skips. The signed JWT and real scope handoff were verified with nonempty memberships, separately from full caller/Hub/Persona/RBAC composition against isolated stores on both backends. The raw touched-scope Bandit delta added test assertions only, compilation passed, Ruff added no diagnostics, and shard coverage added no uncovered tests.

See [Stage 8 of the discovery and revision plan](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md). No new ADR is required; ADR-121 remains Proposed. Preview remains unmounted. Binding writes, live dispatch, approval use, and quota reservation remain off. No serving database was migrated. Acceptance and DoD remain open.
### 2026-12-02: Unmounted Workspace Tool Preview HTTP Adapter

Stage 9 requires canonical verification of the exact personal bearer and its matching unscoped principal, checks strict maintenance state, and validates a small JSON request before opening preview reads. Responses are redacted and no-store. Known unavailable stores, unpublished catalog, and read deadlines produce 503; a ready empty catalog remains successful and unresolved resources retain a generic 404.

The adapter uses published handles and read-only ChaCha and Hub snapshots to check essential revision and RBAC storage. Candidate revision evidence is required only for a candidate. A queued ChaCha worker rechecks publication, carries the checked backend rather than the caller checkout, and holds its bounded slot until it exits even when the request times out. Review fixes were verified on isolated stores; no serving database was contacted or migrated.

Verification: 323 SQLite and compatibility cases, 11 focused live PostgreSQL cases, and 309 Docs, CI, and auth-boundary cases. Bytecode-free compilation and raw touched-scope Bandit show no new production findings or scan errors. See [Stage 9](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-9-unmounted-http-adapter). ADR required: no; [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. The preview route, binding writes, approval use, quota reservation, and live dispatch remain off. Deployed authentication ordering and serving-role readiness remain open.
### Stage 10: Deployed-stack prerequisites (2026-12-02)

The locally assembled app keeps the preview unmounted. In the ASGI probe, Resource Governance can resolve a key before the preview rejects it and its signed JWT identity alone does not admit the request. The same bearer reaches readiness only after canonical verification. The warm process returns 200; a fresh process with initialized AuthNZ and a published registry but no cached owner returns 503. Multi-user startup is not per-owner warm-up.

Disposable PostgreSQL returns 503 for an unpinned operation, an active transaction, and an exhausted pool. With an idle pin and a distinct available checkout the preview succeeds and recovers after saturation. Verification: 147 local SQLite and compatibility cases and 48 live PostgreSQL cases, no skips. No serving database or worker was contacted. Before mounting, verify bearer-only ingress ordering, owner readiness on the receiving worker, and bounded pooled capacity under actual serving roles. Preview route, binding writes, and live dispatch remain off.

ADR required: no; [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. See [Stage 10](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-10-deployed-stack-prerequisites).
Final Stage 10 review: the receiving process returned 503 while cold and 200 after an explicit test-only warm-up of the same fixture files. The SQLite fixture cannot inherit a server content backend. The route probe confirms an ordinary Workspace route is present while the adapter stays unmounted. The PostgreSQL probe distinguishes an actual open driver transaction from a bounded checkout failure. Final local run: 148 passes; full live PostgreSQL scope: 48 passes with eight affected cases rechecked after review; Docs and CI contract run: 305 passes. Ruff, compilation, and pre-commit checks passed; raw Bandit found only test assertions and four unchanged synthetic JWT placeholders.
### Stage 11: Bearer-only ingress (2026-12-02)

The internal server-owned path designation prevents API-key and browser-session resolution in Resource Governance, the virtual-key preflight, and CSRF identity binding. Resource Governance still selects its request policy, charges a verified bearer subject/tenant or the client IP, and enforces existing rate decisions. CSRF validation and the outer drain gate remain. The unmounted HTTP caller uses only canonical AuthNZ verification of the selected bearer, including revocation, account state, and memberships. Strict maintenance precedes the body. The application does not declare the path or mount a route, and bindings and dispatch remain off.

Verification: 334 local regressions and 305 Docs/CI contracts passed. Ruff and bytecode-free compilation passed; raw Bandit found only test assertions and five unchanged synthetic-credential findings, with no scan errors. Serving roles, per-worker readiness, and live checkout capacity were not requalified.

ADR required: no; [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed and [ADR-018](../../Docs/ADR/018-resource-governance-endpoint-policy-and-route-map.md) still governs request ingress. See [Stage 11](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-11-bearer-only-ingress).
Final Stage 11 review: drain admission freezes the outer app classification. The canonical path selects one policy across deployment prefixes and slash aliases; installed governance refuses an unresolved policy. Authentication and RG attribution require current multi-user mode and an initialized multi-user verifier. The selector requires canonical compact bearer syntax and rejects ambiguous credentials without decoding. Session replacement and account lock preserve their public codes, inactive accounts preserve status 400, and configuration failures are redacted. Reviewed verification: 364 local regressions and 305 Docs/CI contracts passed, with no skips. Ruff, compilation, and raw Bandit were checked across all 11 touched Python files with no new non-assertion findings or scan errors. No path, route, binding writes, or live dispatch were activated.
### Stage 12: Receiving-worker readiness (2026-12-02)

- Extended the unmounted preview regression to a fresh process with disposable SQLite. A warm parent or a locally cached different owner did not satisfy the owner's store requirement. A warm owner with no MCP server or an uninitialized server was unavailable. A locally registered native Media definition and the owner's ready store returned only the allowed media.search posture; the shutdown signal restored unavailability.
- The probe guards against preview-triggered store construction and warm-up, MCP initialization, registration/refresh, definition rediscovery, and dispatch. Unready requests returned no-store 503 without reaching Hub or conversation readiness reads. Only test setup published the owner and registry; it supplies server lifecycle state and stubs Media startup, health, and shutdown I/O.
- No new ADR; this verifies the process-local prerequisite under Proposed ADR-121. The preview route, binding writes, and live dispatch remain off. Production worker preparation, live PostgreSQL, real serving-role checkouts, and deployed concurrency were not requalified. The implementation plan retains those prerequisites before exposure.
### Stage 13: Shared PostgreSQL serving prerequisites (2026-12-02)

- An official disposable PostgreSQL fixture connected as a direct non-owner runtime login, not the migration owner or a switched test-admin session. The unmounted preview revision reader refused an unpinned operation. With an explicit test-only idle ChaCha pin, it used a different PostgreSQL backend PID under that same login and effective role, with owner scope and row security verified. The reader enforced a read-only transaction and a one-second statement setting, requested a one-second checkout bound, and failed under local pool exhaustion before recovering. The initial pin stayed idle.
- This qualifies the test role and pool, not the deployment's configured serving role, request pin source, or capacity under expected concurrency. No serving target was identified or contacted. The assembled HTTP middleware opens the operation but does not acquire a pin. These remain requirements before any separately approved exposure. The preview route, binding writes, and live dispatch remain off.
- ADR required: no. [ADR-080](../../Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) is unchanged and [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. See [Stage 13](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-13-shared-postgresql-serving-prerequisites).
### Stage 14: Request pin source (2026-12-02)

- The assembled app has no preview mount or path declaration. HTTP middleware opens a fresh ChaCha operation without a checkout; cache probes run independently, and canonical bearer auth is on the AuthNZ side. The unmounted adapter checks for an owner handle and an existing idle pin; this ingress does not supply one, and an unpinned shared PostgreSQL operation returns 503.
- The disposable non-owner fixture now loads the content pool via the configured DSN and obtains the idle pin from an ordinary Workspace list read. PostgreSQL confirmed the same login and effective role on the pin and the separate bounded reader. Seven local live PostgreSQL cases passed, including ordinary HTTP read cleanup and the one- and two-slot preview cases. No configured serving worker was identified or contacted; its pin source and spare capacity remain unverified.
- ADR required: no. [ADR-080](../../Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) is unchanged and [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. See [Stage 14](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-14-request-pin-source). No preview route, binding writes, or live dispatch were enabled.
### Stage 15: Unmounted PostgreSQL pin preparation (2026-12-03)

- Shared auth/maintenance/body validation executes once. Only the unmounted trusted ingress can prepare a shared PostgreSQL pin, and only from the current initialized pool for the verified owner's published store. The direct adapter still requires an existing pin. A valid idle pin is reused; borrowed or active state is not replaced.
- One new pin is admitted per process before the bounded checkout. Strict scope preparation and cleanup run off-loop, and the producing lease or request operation returns the checkout exactly once to the original pool. Authority or pool withdrawal prevents a handoff. A late checkout after cancellation or timeout cannot attach to the closed request, and admission remains held during actual checkin. The existing separate read-only checkout is unchanged.
- [Stage 15](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-15-unmounted-postgresql-pin-preparation) records the scope and verification. No new ADR: [ADR-080](../../Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) is unchanged and [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. This does not mount a preview route, enable binding writes, enable dispatch, or certify a deployed worker's capacity.
### Stage 15 Verification (2026-12-03)

- 13 focused disposable PostgreSQL cases and 116 SQLite, auth, and middleware cases passed. Cancellation and timeout returned the late checkout exactly once to the original pool, and an overlapping request could not take another pin during preparation or return. The read-only spare used a different real PostgreSQL session under the same configured non-owner login and effective role.
- Pool replacement, closure, and backend withdrawal failed closed without an additional read. Withdrawal after handoff was first reproduced as a stale 200; the regression now requires 503 with no reader checkout. Cleanup also completed while the request event loop was not processing callbacks. Compilation, scoped static checks, and independent re-review found no new production findings.
- No deployment was contacted. Verify the same-request pin and spare capacity in an approved serving worker before exposure. The preview route, binding writes, and live dispatch remain off.
### Stage 16: Signed request through assembled middleware (2026-12-03)

- The test-only ASGI probe uses the middleware configured by app.main with no registered route or listening socket. Drain, unavailable governance, API-key-only credentials, and maintenance stop the request before a content checkout. Signed bearer verification uses real owned user and membership reads; the registry, memory governor, session revocation answer, and baseline role enrichment are controlled locally.
- The receiving operation begins unpinned, attaches an idle pin, and uses a separate read-only session as the same configured non-owner login and effective role. PostgreSQL reports a one-second statement timeout and the probe observes a one-second checkout bound. A second signed request can take a new pin after lease cleanup. Separate official disposable databases keep AuthNZ/Hub and ChaCha schema ownership apart.
- 14 disposable PostgreSQL cases and 116 SQLite/auth/middleware cases passed; the strengthened combined probe passed its focused follow-up. No serving deployment was identified or contacted. The preview route, binding writes, and live dispatch remain off. ADR required: no; [ADR-080](../../Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) is unchanged and [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. See [Stage 16](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-16-signed-request-through-assembled-middleware) for the serving-worker prerequisites.
### Stage 16 follow-up: assembled cancellation and overlap (2026-12-03)

- The signed in-process ASGI probe pauses after a physical PostgreSQL checkout and separately inside a read-only revision worker. Cancellation reaches the original adapter in both cases. An overlapping request receives 503 without another pool checkout attempt. The late checkout does not attach; when cancellation happens after handoff, the pin returns while the still-active reader retains its own checkout.
- The probe waits for every started lease and reader and verifies a new signed request can use the pool after cleanup. All three assembled-stack PostgreSQL cases and 116 SQLite/auth/middleware cases passed; the independent re-review found no remaining blocker. This covers ASGI task cancellation, not deployed client disconnects or serving-worker capacity.
- Test and documentation only. No preview route, binding writes, live dispatch, or deployment changes. No new ADR; ADR-080 ownership and Proposed ADR-121 are unchanged.
### Stage 16 follow-up: real loopback disconnect and pool capacity (2026-12-03)

- The requester confirmed that no staging server exists. The hosted staging plan contains examples and the repository deployment inventory exposes publishing environments, not an API serving target. No deployment was contacted or created.
- One disposable loopback probe passed using Uvicorn 0.35.0 HTTP/1.1, the assembled middleware, and the internal ChaCha checkout helpers. A real TCP close delivered http.disconnect. The handler did not cancel while its controlled reader was still active. No preview adapter was mounted or exposed.
- The idle pin and distinct read-only reader occupied both slots of the disposable non-owner PostgreSQL pool. A third acquisition timed out in 1.005 seconds; both slots recovered after release. This is one local transport and capacity observation, not staging qualification. Before exposing preview, verify the intended disconnect and cleanup contract through the real proxy/server and measure pool headroom with ordinary traffic in an approved receiving worker. Binding writes and live dispatch remain off. No production behavior or ADR changed.
### Stage 17: Post-body disconnect handling (2026-12-03)

- The unmounted verified ingress now watches for a disconnect only after consuming and validating the complete body. Disconnect stops the preview task without masking caller cancellation or its deadline. A ready checkout cannot attach after either disconnect or caller cancellation has been observed. The direct verified helper is unchanged.
- The request's pin can return independently of a committed PostgreSQL revision reader, which retains and returns its own checkout. The assembled middleware regressions distinguish checkin from discard and confirm recovery for a new request. The neutral local HTTP/1.1 probe observed a real TCP close, recovered the request pin while the reader was still active, and recovered both slots after reader completion.
- See [Stage 17](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#stage-17-post-body-disconnect-handling) for verification and remaining deployment checks. The preview route, binding writes, and live dispatch remain off. ADR required: no; [ADR-080](../../Docs/ADR/080-chacha-postgres-checkouts-owned-by-entry-points.md) still governs checkout ownership and [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed.
### Stage 17 follow-up: Superpowers code review (2026-12-03)

- Reproduced post-body receive errors wrapped by request middleware and a queued reader that could start after the watcher observed disconnect. Handle known wrapped transport failures without suppressing unexpected failures or outer cancellation. A stop signal now reaches queued committed revision workers before admission; workers that already entered keep their checkout.
- Added regressions for the assembled receive layers and a real prepared PostgreSQL pin that must return to its original pool without attaching after disconnect or caller cancellation. The active-reader regression now requires the actual guarded query to succeed and the original reader to return its checkout.
- See the [Stage 17 follow-up](../../Docs/superpowers/plans/2026-12-02-workspace-tool-discovery-revisions.md#superpowers-review-follow-up) for verification. No new ADR or deployment change. The preview route, binding writes, and live dispatch remain off.
### Conversation tool-disable admission contract (2026-12-10)

- Implemented the local, unmounted deny-only projection for the four canonical native read-only Workspace tools on dev base `abf356d739`. Matching owned scope, preference and published catalog evidence freezes conversation disables for one turn. Projection still takes current policy decisions and preserves confirmation and caps. Refusal, verified absence and an explicitly empty projection are distinct.
- Verified 37 new cases, 59 existing Persona policy cases and six Docs/Backlog checks: 102 passed, no skips. The malformed-scope regressions failed before validation was reordered and passed afterward. Ruff and bytecode-free compilation passed; raw touched-scope Bandit found 31 low B101 test assertions only and no errors. Shard guard found zero newly uncovered files. Independent Superpowers review and re-review addressed all three findings.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-admission.md) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-admission.md). ADR required: no, this does not establish a persistence, public interface or serving decision. [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) remains Proposed. No preference storage/writes, route mount, Workspace binding writes, approval or quota use, dispatch, or deployed verification. TASK-13246 remains In Progress.
### Owner-scoped conversation tool preference reader (2026-12-10)

- Added one committed, owner-scoped read of the private preference slot and the conversation's exact current scope. Unavailable data refuses; a provisioned NULL is verified absence. Reset retains the row and advances the revision, including repeated resets and returns to the same values. A recreated conversation has distinct incarnation evidence.
- Final isolated verification: 149 passed, no failures, errors or skips, including 18 SQLite and 23 official disposable PostgreSQL 18 reader cases. Covered stale revisions, reset/reselection, row identity, ordinary parent purge/recreation, scope drift, exact trigger and policy metadata, byte limits before fetch, and refusing caller transactions or backend refresh. The existing admission, policy, Docs/Backlog and selected unmounted preview contracts also passed.
- Superpowers review and follow-up verified the four fixes, including preserving the canonical PostgreSQL predicate grouping. Ruff, bytecode-free compilation and shard guard passed. Raw touched-scope Bandit found 46 low test assertions, three unchanged context findings matched to the baseline, and zero errors. No new production findings.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-preference-reader.md) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-preference-reader.md). ADR required: no for the unregistered reader and fixture schema; [ADR-121](../../Docs/ADR/121-workspace-tool-profile-admission.md) stays Proposed. No migration registration, serving target, preference writer, preview mount, Workspace binding writes, approval or quota use, or live dispatch. This does not prove Workspace membership, a serving purge role, or restore fencing. TASK-13246 stays In Progress.
### Conversation tool preference lifecycle qualification (2026-12-10)

- Ran the existing single-conversation store operations against file-backed SQLite with foreign keys on and the official isolated PostgreSQL 18 non-owner runtime. The PostgreSQL runtime had SELECT but no direct row write or truncate privilege on the private slot; fixture-only owner setup installed the proposed schema.
- Trash keeps the physical preference row but refuses the read even at the current tombstone epoch. Restore retains the preference and revision under a fresh scope. Committed permanent purge removed only the intended row; same-ID creation inherited neither the old slot nor its incarnation.
- Final verification: 49 passed, no failures, errors or skips, including the complete 43-case reader suite and six Docs/Backlog checks. Superpowers review and re-review covered fixture scope restoration, the current Trash epoch, cascade before retry, and column privileges. Ruff, bytecode-free compilation, and shard coverage passed; raw Bandit found only 75 low test assertions, with no scan errors.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-preference-reader.md#lifecycle-and-registration-prerequisites) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-preference-reader.md#task-2-qualify-ordinary-trash-restore-and-purge-without-activation). First-slot provisioning, alternate purge writers including Workspace bulk deletion and privacy erasure, and whole-database restore fencing remain open. ADR required: no for fixture-only qualification. No schema registration, preference writer, preview mount, Workspace binding writes, or live dispatch. TASK-13246 stays In Progress.
### Workspace and privacy purge qualification (2026-12-10)

- On file SQLite and isolated PostgreSQL 18, the actual Workspace hard-delete store removed the committed preference rows of both live and previously trashed chats while preserving the other Workspace and its preference. The PostgreSQL runtime had no direct preference-table write privilege.
- SQLite data-subject chat erasure removed slots for ordinary subject-owned chats and chats attributed by receipt after a Sync writer change. It retained the unrelated chat and the original receipt with only its conversation reference cleared. The receipt-less fallback was tested with a synthetic fixture, not as a historical migration. Removing the cascade from test-only DDL produced three orphan assertions as expected.
- All 45 reader tests passed. The final privacy and Docs/Backlog run passed 19 tests with three existing SQLite-only erasure skips on PostgreSQL. The old six-field Chatbook export assertion reproduced separately on both backends; the update preserves the exact current graph field list under [ADR-138](../../Docs/ADR/138-chat-horizon-4-native-fork-sync-v2-citations-roleplay-media-and-spec-voice.md) and checks nested receipt metadata and digest values. Superpowers re-review closed the findings. Ruff, bytecode-free compilation, and shard coverage passed; raw touched-scope Bandit reported 123 low test assertions and no errors or other findings.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-preference-reader.md#lifecycle-and-registration-prerequisites) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-preference-reader.md#task-3-verify-remaining-conversation-purge-writers). ADR required: no for test-only verification. First-slot provisioning, whole-store restore fencing, alternate writer configurations and any PostgreSQL shared-content privacy erasure remain open. No production code, schema registration, preview mount, binding writes, or live dispatch changed. TASK-13246 stays In Progress.
### Whole-store restore characterization (2026-12-10)

- On a disposable SQLite file, the existing backup and restore helpers replayed a committed snapshot containing a provisioned NULL preference. Before restore, a narrower preference invalidated the old read and moving the chat invalidated the earlier frozen turn. After restore, a fresh handle recovered the exact old scope, incarnation, epoch, preference revision and payload; the diagnostic confirmed that neither retained input was refused by the local capture or projection. The retained regression checks equality, not acceptance as a requirement.
- The SQLite lock probe is not evidence invalidation, and PostgreSQL C09 session checks do not prove worker shutdown or prevent reconnects. The legacy PostgreSQL dump restore must be fenced or refused separately. Before registration enforce a verified offline handoff with no retained turns, or separately approve an off-snapshot non-reused generation checked at capture and use. Unknown restore state stays unavailable. No production fence is implemented. No PostgreSQL restore, serving operation, schema activation, preview mount, preference or binding writes, or live dispatch changed.
- Final verification: 113 passed with no failures, errors or skips, including the complete reader and admission suites, SQLite backup integrity and private-receipt recovery, and Docs/Backlog checks. PostgreSQL reads used official fixtures. Ruff, bytecode-free compilation and shard coverage passed; raw touched-scope Bandit found 97 low test assertions only, with no errors. Superpowers reviewed the boundary and confirmed the legacy-path documentation correction.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-preference-reader.md#whole-store-restore) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-preference-reader.md#task-4-characterize-whole-store-restore). ADR required: no for fixture-only characterization; a durable restore rule and schema registration need separate assessment. First-slot provisioning, restore fencing and PostgreSQL shared-content erasure remain open. TASK-13246 stays In Progress.
### Single-consumer offline handoff rehearsal (2026-12-10)

- A spawned SQLite consumer closed its database handles while retaining a captured turn. The native fixture lock refused a second start and a restore even when SQLite itself granted an exclusive lock. The refused restore left database and journal bytes unchanged. Omitting only the lifetime lock reproduced the unsafe copy in the diagnostic.
- The controller joined the original process, closed fixture readiness, and blocked a startup attempt during committed verification. A fresh consumer used the restored restrictive preference only after an exact read matched. A corrupt backup and an intact restored schema missing the owned slot both left startup unavailable after the lock was released. Only phase/projection outcomes crossed the test IPC.
- Combined verification: 116 passed, no failures, errors or skips. All three final handoff variants passed again after Superpowers review, without adding overlapping counts. Ruff, bytecode-free compilation, and shard coverage passed; raw touched-scope Bandit found 22 low test assertions only and no errors. PostgreSQL was used for reader coverage, not restore.
- [Design](../../Docs/Design/2026-12-10-conversation-tool-preference-reader.md#single-consumer-handoff-rehearsal) and [plan](../../Docs/superpowers/plans/2026-12-10-conversation-tool-preference-reader.md#task-5-rehearse-an-offline-consumer-handoff). ADR required: no for a fixture-only rehearsal. Production still needs a trusted owner for all consumers and restore entry points, plus deployment and failure proof. No production guard, route, schema registration, preference or binding writes, or live dispatch changed. TASK-13246 stays In Progress.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
