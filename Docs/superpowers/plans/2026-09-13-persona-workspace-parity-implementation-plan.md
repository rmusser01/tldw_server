# Persona Workspace Parity Implementation Plan

> **For agentic workers:** Use executing-plans or subagent-driven-development to implement one reviewable stage at a time. Stage 1, 2A and local 2B shipped in PR #2963, strict Stage 2C in PR #3041, and Stage 2D qualification in PR #3055. The parent remains open for the later stages and provisioning-dependent acceptance.

**Goal:** Bring Persona/Workspace defaults into reviewed behavioral parity with Chatbook dev and safely adopt them in personal Research Workspace conversations. This is one part of the requester's 1:1 Chatbook feature-set goal for chat, Workspaces, Personas, and agents. Preserve the server's authenticated ownership and permission boundaries when matching features.

**Architecture:** Retain per-user Persona and Workspace ownership and the existing conversation identity model. Resolve startup defaults once, preserve explicit choices, and use MCP Hub for permission-profile authority. Research Workspace adopts the resulting contract after backend gates pass.

**Tech Stack:** Python/FastAPI/Pydantic, ChaChaNotes SQLite/PostgreSQL, MCP Unified/Hub, pytest; existing React/TypeScript chat hooks and Vitest for the later integration stage.

**Spec:** `Docs/Design/2026-09-13-persona-workspace-parity-assessment.md`; existing product contract `Docs/Product/Workspace_Persona_Defaults_PRD.md`.

**Tracking:** #2950 and assessment TASK-15154.

**ADR check:** No new ADR is required for the Stage 2 delivery record. Reassess ADR needs before changing tool-profile binding, provisioning, or Research startup behavior.

| Stage | Backlog task | Dependency |
| --- | --- | --- |
| 1: Resolver hardening | TASK-13244 | None |
| 2: Choices and provenance | TASK-13245 | TASK-13244 |
| 3: Tool-profile parity | TASK-13246 | Delivered Stage 2 contract and focused #1922 binding design |
| 4: Provisioning/backfill | TASK-13248 | Delivered Stage 2 contract and TASK-13246 |
| 5: Research adoption/closeout | TASK-13247 | TASK-13248 and all preceding backend gates |

## Global Constraints

- Pin and recheck both dev SHAs at implementation start and closeout. Assessment baseline: server `c70387f496d82fcee92926bf3715bf5cd240ba88`; Chatbook `4cba44e6124a107cfb3210bf0985b84d514a96da`.
- Backend first. Stage 5 includes a separately reviewed frontend integration; no Buddy/animation or design-system backlog changes.
- No Persona prompt/name/avatar/policy snapshots in Workspace defaults. Voice/style stay null.
- Existing session identity > explicit new-session choice > Workspace default > system fallback. Explicit None is a choice, not missing input.
- Preserve server auth, ownership, scope, optimistic locking, approval, and revocation checks. Local Chatbook ids are not server ids.
- Any new SQL remains within DB_Management. Use existing Jobs for a user-visible bulk backfill; do not add a new scheduler.
- One implementation PR per reviewable unit; split a stage further when its contract and runtime changes need separate review. Stage 3 is gated by a focused #1922 contract, not permission to enable an unvalidated profile string.
- Every stage needs its Backlog task, regression evidence, touched-code Bandit results, and a scoped commit. Keep required human-written Change summary policy for implementation PRs.

## Stage 1: Effective Resolver Privacy And Diagnostics

**Goal:** Make the existing V1 effective-default API a reliable basis for parity.
**Success Criteria:** Hidden references are redacted; malformed defaults remain distinguishable from unset; disabled/inactive states are explicit; transient DB failures retain existing error mapping; the regression baseline passes.
**Tests:** Effective-state API matrix, log redaction, invalid persisted JSON, and historical migration coverage.
**Status:** Complete; resolver hardening and its regression tests were delivered through integrated [PR #2963](https://github.com/rmusser01/tldw_server/pull/2963), merged into dev on 2026-09-27. Original focused implementation review: [PR #2957](https://github.com/rmusser01/tldw_server/pull/2957).

**Files:**
- Modify `tldw_Server_API/app/api/v1/endpoints/workspaces.py` (existing parse/resolve/projection helpers).
- Modify `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py` (row normalization only if needed to preserve invalid-storage state).
- Test `tldw_Server_API/tests/Workspaces/test_workspace_assistant_defaults_api.py`.
- Test `tldw_Server_API/tests/ChaChaNotesDB/test_workspace_assistant_defaults_db.py`.

**Interfaces:** Keep `WorkspaceResponse.assistant_defaults` and `effective_assistant_default` wire shapes. Management-authorized stored defaults may retain their reference; effective `permission_denied` must have null kind/id/label/memory mode. Retain existing deleted-Persona management behavior unless a deliberate API change is tested and documented. Any DB-only corruption flag is computed on load and is neither persisted nor added to the public response.

- [x] Repair the baseline migration test first: replace the version-rewound modern DB setup with an actual v48 fixture or isolated v48-to-v49 migration unit case plus a valid historical full-upgrade fixture. Do not change production migration registry checks. Demonstrate that the test still fails if the assistant-default column migration is removed.
- [x] Add API tests in the existing fixture module. Start with a hidden/missing Persona id inserted via the DB helper; use `_install_workspace_overrides` and GET the Workspace. Assert only the effective view is redacted and that a legitimate settings owner still receives the stored reference.

```python
def test_effective_default_redacts_permission_denied(workspace_app, db):
    row = db.upsert_workspace("ws-private", "Private default")
    db.update_workspace(
        row["id"],
        {"assistant_defaults_json": _assistant_defaults_payload("hidden-persona")},
        row["version"],
    )
    _install_workspace_overrides(workspace_app, db)
    try:
        with TestClient(workspace_app) as client:
            response = client.get("/api/v1/workspaces/ws-private")
        assert response.status_code == 200
        assert response.json()["effective_assistant_default"] == {
            "status": "unavailable", "source": "workspace",
            "assistant_kind": None, "assistant_id": None, "label": None,
            "persona_memory_mode": None, "degraded_reason": "permission_denied",
        }
    finally:
        _clear_workspace_overrides(workspace_app)
```

- [x] Add log redaction coverage for `_parse_workspace_assistant_defaults` with a unique private marker in an invalid assistant_kind and an unknown key. Capture a Loguru warning sink and assert neither marker nor full payload appears. Exercise non-string dict keys as well: logging itself must not raise while sorting heterogeneous keys.
- [x] Add absent/null, invalid JSON string, non-object JSON, invalid object, inactive Persona, feature-disabled Persona, and DB-error cases. Use a dedicated test fixture for malformed storage; keep SQL in the existing DB test layer. Assert no profile lookup occurs when Persona support is disabled, and preserve mapped 5xx on DB failure.
- [x] Run the new regressions red. Apply the smallest changes: log only bounded error category/type and Workspace context; redact permission-denied effective identity; preserve a corruption indicator through DB normalization; consult the same Persona feature policy used by its existing endpoints. Do not import an API module into DB_Management.
- [x] Run both test files, `git diff --check`, and Bandit on the two touched production files. Record failures separately from skips. Commit as `fix: harden workspace persona default resolution` and link TASK-13244/#2950.

**Verification:** 159 tests passed across Workspace defaults DB/API, Workspace CRUD API, and chat conversation unit tests. Isolated v48-to-v49 migration plus the retained historical v4 schema full-upgrade path replace the invalid version rewind. Mutation checks fail when column creation or the corruption flag is removed. Bandit reports zero findings/errors for both production files and test scans (test assertions excluded). API-only and whole-stage independent reviews found no actionable issues. Expanded v59 coverage had 55 passes and three pre-existing source-catalog fixture failures, reproduced with the original DB normalizer restored; no migration guard changed. See the assessment's Stage 1 record for baselines and remaining validation limits.

## Stage 2: Durable Choices And Startup Provenance

**Goal:** Persist explicit None and the actual origin of a conversation's Persona before enabling provisioning or new consumers.
**Success Criteria:** Clear survives restart/backfill; saved chats are independent of default changes; old API callers retain behavior; default resolution and provenance cannot be forged by a caller.
**Tests:** Schema/DB/API round trips, create/retry/resume, stale Workspace version, identity selection precedence, and memory-mode behavior.
**Status:** In Progress for provisioning-dependent acceptance. PRs [#2963](https://github.com/rmusser01/tldw_server/pull/2963), [#3041](https://github.com/rmusser01/tldw_server/pull/3041), and [#3055](https://github.com/rmusser01/tldw_server/pull/3055) delivered the scoped 2A-2D work. TASK-13245.10 through .14 record delivered qualification, PostgreSQL prerequisites, and CI integration. TASK-13245 and #2950 remain open. Contract: [choice/provenance design](../../Design/2026-09-13-persona-workspace-choice-provenance-design.md).

**2026-09-27 Stage 2C planning:** TASK-13245.6 tracks the [current-dev refresh](../../Design/2026-09-27-persona-workspace-strict-startup-refresh.md) and [focused strict-startup plan](2026-09-27-persona-workspace-strict-startup-implementation-plan.md), pinned to server dev `9668e1454b0b28b7a4de13e1a35496fa0b368c42` after native history/fork integration. Storage is now SQLite 72/PostgreSQL 76; migration numbers must be rechecked before execution. This is planning, not strict-route activation or Stage 2D closeout. Native identity locks, Workspace admission closure and permanent receipt lifecycle are explicit prerequisites.

Fresh unmodified 10-file baseline: **490 passed, one failed, one skipped, six warnings**. Persona startup/provenance/prompt/memory cases pass. The independently reproduced upstream native PostgreSQL cascade retry transaction leak is tracked separately in TASK-13245.7; its owned-read diagnostic is not a committed fix or green-suite claim. Resolve that prerequisite before lifecycle qualification. The refreshed design requires requester review before runtime execution.

### Slice 2A Execution

**Goal:** Persist and expose durable Workspace opt-out without adding startup provenance or provisioning.
**Success Criteria:** Registered v68 migrations preserve legacy storage; defaults and opt-out update atomically; read-only API state survives lifecycle operations; new clone/import destinations conservatively opt out.
**Tests:** SQLite/PostgreSQL fresh and genuine v67 upgrades, clear/set/omit/conflict/restart, clone/import, API read-only projection, cached-writer hazard and offline upgrade checks.
**Status:** Complete; delivered through integrated PR #2963 into dev on 2026-09-27. Historical implementation baseline: 60 Workspace defaults DB/API tests passed; server dev used schema v67 and branch `codex/persona-workspace-explicit-none` started at reviewed design `0f227ffa1f4e496e6b040425bf82de476c3ef14e`. Current merged migration versions and verification are recorded in the integration closeout below.

- [x] Write and observe failing persistence, migration, lifecycle, and API regressions.
- [x] Implement paired storage writes and current registered migrations; protect clone/import choices without adding Persona-sharing authority.
- [x] Document offline upgrade/rollback limits, validate both supported backends, run touched-scope Bandit, and review independently.
- [x] Commit and open a draft implementation PR; keep 2B/2C/2D and the parent issue open. [PR #2959](https://github.com/rmusser01/tldw_server/pull/2959), stacked on design PR #2958; implementation commit `a664bfc9e2`.

**2A verification:** Initial broad Workspace CRUD/defaults/creation/import/clone and migration regression: 246 passed, 16 PostgreSQL skips, zero failures. A further 21 historical migration tests passed. After the final compatible-initializer race guard, the targeted storage/bootstrap/historical rerun passed 37 tests; the independent review rerun passed six failure/rollback/interleaving cases with no remaining findings. Review found and fixed a real SQLite implicit-commit gap: all legacy and shared schema helpers now finish before the final migration transaction. A compatible competing initializer is rechecked under the transaction without rerunning the backfill. This deterministic interleaving test is not a live multiprocess certification. Bandit production/test scopes: zero findings/errors (test assertions excluded); compilation succeeds. Ruff is clean on other touched files and retains four unchanged endpoint BLE001 findings, reproduced at HEAD. [Maintenance runbook](../../Code_Documentation/Workspace_Persona_Defaults.md) documents cached-writer hazards and unsupported mixed-version/old-binary rollback.

**2A live-backend follow-up (2026-09-13):** The official PostgreSQL fixture passed all six opt-out backend cases on PostgreSQL 18.6. The combined opt-out migration/storage, Workspace defaults DB/API, PostgreSQL clone lifecycle and v67 migration run passed **114 tests, zero failures/skips, five warnings**, with `TLDW_TEST_POSTGRES_REQUIRED=1`. A dedicated test container/port left other agents' stopped containers untouched. No code changes were required; fresh touched-scope Bandit scans again report zero findings/errors. This closes the previously open live PostgreSQL validation gate, not the offline maintenance, human-written Change summary, or PR merge requirements. Logs: `/tmp/persona-optout-pg-required.log`, `/tmp/persona-optout-live-regression.log`. CodeRabbit skipped the draft PR, so its green status is not review evidence.

**2A baseline refresh:** Server dev `beac8e9449b0e2fa90bdab89cf8cbf7905d2b915` and Chatbook dev `fbf374c9d32144d5dd23fd44c9adc0e77f00d58f` verified on 2026-09-13; scoped diffs from the assessment baselines show no changes to the relevant Workspace defaults implementation, tests, or Chatbook migration. This slice adds durable choice only, not full parity.

### Slice 2B Local Execution

TASK-13245.3 delivered the [focused local startup provenance implementation plan](2026-09-13-persona-startup-provenance-implementation-plan.md) in [draft PR #2961](https://github.com/rmusser01/tldw_server/pull/2961), stacked on 2A. TASK-13245.4 executes it on `codex/persona-startup-provenance`. All lifecycle/transport protections must ship with provenance in one activation unit; strict startup receipts and send-time admission remain 2C. The original 71-pass planning baseline and documentation-only validation statements are historical planning evidence, not runtime activation evidence.

- [x] Stages 1-4: bounded four-key reference-only value, shared effective resolution, registered SQLite/PostgreSQL v68-to-v69 migrations, transactional final identity/title/origin selection, normalized identity/memory invalidation, privacy-safe read projection and untrusted transport boundaries. Individually spec/quality reviewed through `6a8da29037107da8f901c7095841b9a70712a8ec`.
- [x] Final core/API/SQLite/live-PostgreSQL gate: 697 passed, 26 warnings, zero failures/skips, 203.96s; `/tmp/persona-stage5-core-postfix.log`. Official required PostgreSQL fixture on PostgreSQL 18.6, including seven storage races and six creation/default races, upgrade/rollback/reopen/repair, cached old-writer limits and 19 new owner/cache cases.
- [x] Final six-file Character/library/import/export gate: 394 passed, three pre-existing skips, 25 warnings, zero failures, 463.54s, exit 0; `/tmp/persona-stage5-character-transport-owner-final.log`. Skips are Resource Governor limits, V3 format fixture and removed streaming route. The two disjoint final gates total 1,091 passed, three skips, zero failures; intermediate counts are not added.
- [x] All 34 changed Python paths compiled; whitespace checks passed. Ruff 60 versus 66 base findings, none new. Production Bandit zero findings/errors; tests excluding only B101 have eight base-matched findings versus nine at execution base `8876d2d187`, none new. Full command/artifact record is in the focused plan.
- [x] Final writer/read/transport audit and [operational runbook](../../Code_Documentation/Workspace_Persona_Defaults.md): maintenance through schema v69, no rolling upgrade or data-preserving old-binary downgrade, safe origin redaction and unsupported transports. Clone snapshot model/service unchanged; snapshots contain no conversations. PostgreSQL Character WorldBook baseline failure is explicitly disclosed, not fixed or certified by the other PostgreSQL passes.
- [x] Final independent whole-branch spec/quality review complete. Its cached-client-alias ownership regression was fixed in `4f1af51224`, preserving client attribution and wrong-owner checks; scoped re-review approved. The shared Character fixture now supplies its existing authenticated owner at construction and passed independent review and full affected acceptance.
- [x] Published [draft PR #2963](https://github.com/rmusser01/tldw_server/pull/2963) on #2961 after confirming the planning parent is still open/draft. TASK-13245 and #2950 remain open.
- [x] Removed only the task-created PostgreSQL container/temporary volume after all test and review processes exited. Shared containers remain untouched.
- [x] Human requester supplied the required Change summary verbatim; its reliability, access-control and import-forgery rationale was assessed before the normal PR #2963 merge. Local test completion alone did not authorize merge.

**2B final ref refresh (2026-09-14):** Server dev `1e0bb6feddab5a9e4be794ea44ea21b9ea29bf30` and Chatbook dev `87a3de4493d7c78d0263c184ccaf2f590c9c277e`. Since planning refs `ebdeeac384c58559fa90fd3a5f79f5262ae190d5` / `4631b60f8dd9623fc55bf16f4a37e29fcb1240c7`, changes are server VZ drill tooling/docs and Chatbook Notes/import/sync, Library/console-access UI, first-run and release files. The compared Chat/Workspace/Persona contract paths remain unchanged. Server dev remains schema v67; this stack uses v69 after 2A v68. No rebase or Chatbook checkout modifications. Preserve the server's approved unavailable-default fail-closed behavior and the existing custom-prompt difference from Chatbook; source comparison is not Chatbook runtime or full parity certification.

**2026-09-25 integration:** The complete stack is being rebased onto server dev `a2f5e1b816cfe189db7f553a1ccf8d481dc2edbe` for PR #2963. Dev now has SQLite v68 and PostgreSQL v72; the rebased opt-out and provenance migrations reserve SQLite v69/v70 and PostgreSQL v73/v74. Older validation/version lines above and below describe the original reviewed stack, not the current integration result. TASK-13245.5 tracks the new test and review gates.

**2026-09-27 integration closeout:** PR #2963 merged normally into `dev` at `2026-09-27T10:40:42Z`, merge commit `056d9adbb3f50243183ba8c6a3e9b367a21f1799`, from exact head `e5064376a67997901c2c33ddfe9e83b233c97bdf` on base `0727e9ee3278569032d492532d9931cc6a0d5f6b`. All 70 hosted checks passed; 26 checks were skipped by workflow conditions and cubic was neutral. Fresh formal/inline/discussion inspection was unchanged; Qodo's exact-head review found zero bugs and retained the two reasoned no-code dispositions in comment 5839111960. The requester-owned Change summary passed the human gate. No administrator bypass was used. The merge tree is identical to the verified PR head.

Final focused integration passed **1095 tests, four existing macOS Bash >=4 skips, 27 warnings, no failures** in 219.63 seconds, including all 734 Persona/Sync cases with official isolated SQLite/live-PostgreSQL fixtures plus license/MCP/VN/Chat Macros cases. Production Bandit has zero findings/errors across 14 files; compilation, modified CI-test Ruff, OpenAPI fingerprint/type generation, shard coverage, whitespace and actionlint pass (unavailable external ShellCheck/Pyflakes disabled). Evidence: [PR comment 5854885055](https://github.com/rmusser01/tldw_server/pull/2963#issuecomment-5854885055) and TASK-13245.5. Historical unrelated CI/MCP baseline failures were not rerun or claimed fixed. The task-specific rebase plan is retained in the merge commit's Git history and removed from the active tree after closeout. Stage 2C strict startup receipts/send-time admission, 2D verification, tool-profile/provisioning and Research Workspace adoption remain open; this delivery is not broader parity certification.

### Stage 2 Delivery And Remaining Acceptance

PR #3041 delivered strict startup and both PostgreSQL prerequisites (TASK-13245.12 and .13). PR #3055 delivered Stage 2D qualification and listing-ownership regression coverage on 2026-10-04. See the [qualification plan](2026-09-29-persona-workspace-stage2d-qualification-plan.md#delivery-closeout-2026-12-01) for the merge and CI disposition. Provisioning/backfill in Stage 4 must still demonstrate that a durable explicit None survives provisioning. The older integration checkpoints below describe their original publication state.

The [Stage 2D qualification plan](2026-09-29-persona-workspace-stage2d-qualification-plan.md) is executed under TASK-13245.10 in [PR #3055](https://github.com/rmusser01/tldw_server/pull/3055). Strict 2C [PR #3041](https://github.com/rmusser01/tldw_server/pull/3041) merged normally into dev at `2026-10-01T01:28:52Z`, merge `85ede1f1df10c03505c603e4183920edcb7cbfef`, with all seven exact-head required gates, fresh reviews and the approved requester summary satisfied without bypass. TASK-13245.8 is Done. The initial post-parent-merge checkpoint qualified 252 unique child tests, with separate 266-case prompt/Docs/workflow guards and overlapping 212-case final Docs validation; those counts describe that historical source, not a later dev rebase. Its own requester summary is approved and unchanged. Stage 2D adds tests/documentation only, not runtime features or UI controls. Broader Stages 3-5 remain separate. Earlier planning and test checkpoints below are historical, not current runtime status.

**2026-10-04 pre-merge checkpoint:** All seventeen child commits replay identically onto actual dev `502da5bf0ccd1bc3aa4323e0d0fc430f36821a78` at source `74cfdb444c7e59acce9b6b4c4219f4eca2e6b1ad`; qualified successor `83c6c3a936118368c416359939d1e462e98599bc` is published. Its complete qualification retains 258 whole suites, 5,885 unique cases, 5,867 passed, 16 unchanged skips, two unchanged xfails, 221 warnings and zero failures/errors in 3,160.47s. All 252 original child cases, including required official PostgreSQL cases, pass. A subsequent source-pinning typing-only correction preserves the complete behavioral AST after stripping two identity casts and callback typing. The changed whole file passes Mypy/Ruff and both native workers' 18 executions; both fresh complete 188-case app/tool orders pass. The optional seven-file Mypy audit retains 173 unchanged diagnostics elsewhere, not a clean whole-child typecheck. The earlier full-matrix and hosted Jobs/required-gate results belong to `83c6c3a`, not a fresh full run or hosted qualification on this successor. Final successor publication guards, exact-head CI/review and normal merge remain required. Prior failed/interrupted evidence and broader parity limits remain intact; see the linked Stage 2D plan.

Final parent source integration passed 795 tests with two existing Redis expected failures and no unavailable-backend skips; official isolated SQLite/live PostgreSQL executed and production 17-file Bandit was clean. The exact-head hosted Sync shard passed 2411 tests/one skip, including the original accepted-apply/recovery node; its historical intermittent root remains unreproduced, not repaired. At merge the ancillary full-suite summary was queued and its subsequent Character Chat rate-limit job had not run; only required gates are claimed complete. Delivery evidence is in TASK-13245.8/.14 and [comment 5922046787](https://github.com/rmusser01/tldw_server/pull/3041#issuecomment-5922046787).

The [Stage 2C execution plan](2026-09-27-persona-workspace-strict-startup-implementation-plan.md) is the detailed contract. Requester-approved follow-up amendments add idle outermost startup/replay ownership and post-commit responses, strict-only Unicode/byte/body bounds, immutable database-owner admission and typed resolver-error translation. Session preparation/preview/complete-v2 remain global-only, with deliberate Workspace rejection tests. Supported Workspace Persona generation uses ordinary scoped chat. The TASK-13245.7 lifecycle prerequisite was repaired before TASK-13245.8 execution. Stage 2D independently reproduced a PostgreSQL Workspace-listing defect. TASK-13245.11 added caller-transaction regressions. The identical owned-read runtime fix already upstream in `460e837fc8` was absorbed on rebase. PR #3055 delivered the regressions without a production runtime change or relaxed guard.

**Historical pinned-stack qualification:** The complete gate passed 1690 tests/13 intentional backend skips/19 warnings, all 1703 nodes reconciled; operational exclusions are bounded in the Stage 2D plan. On parent `36d760251e76911916442f3457ae82fc58137a8a`/then-dev `5910412fba589dc0547fac295bb35948496435ce`, all 98 affected prompt/listing cases passed without skips. The parent's v77 upgrade correction was qualified separately; the earlier cold-bootstrap timing failure was retained, not reclassified as a baseline defect or demonstrated root-cause repair. Those checkpoints preceded the parent merge, child dev retarget and approved child summary now recorded above. They do not replace fresh local and exact-head delivery qualification for a later rebase. Broader Stages 3-5 are unchanged.

**Files:**
- Modify `tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py` and `tldw_Server_API/app/core/DB_Management/chacha/conversation_store.py`.
- Modify `tldw_Server_API/app/api/v1/schemas/workspace_schemas.py`, `chat_session_schemas.py`, and `chat_conversation_schemas.py` in the same schemas directory.
- Modify `tldw_Server_API/app/api/v1/endpoints/character_chat_sessions.py` and the Workspace defaults PATCH path.
- Reuse existing `tldw_Server_API/app/core/Workspaces/assistant_defaults.py`, whose startup resolver is already called by chat creation; share Stage 1 effective resolution without a parallel resolver.
- Extend existing Workspace defaults tests and `tldw_Server_API/tests/Chat/unit/test_chat_conversations_api.py`; add `tldw_Server_API/tests/Workspaces/test_workspace_assistant_startup.py`.

**Proposed wire contract to finalize before implementation:** dedicated `POST /api/v1/chats/workspace-startup`, not additional ignored fields on the legacy create route.

```json
{
  "scope_type": "workspace",
  "workspace_id": "workspace-id",
  "workspace_assistant_selection": "inherit",
  "workspace_assistant_default_version": 7
}
```

`workspace_assistant_selection` is required on the dedicated strict route with an extra-forbid request model. Legacy `/chats/` keeps today's behavior: omitted identity on new Workspace chats already inherits; explicit null in kind/id/character_id suppresses it; explicit identities win and parent/global requests bypass defaults. Old servers silently ignore unknown body fields, so strict clients must use the distinct route and must never downgrade rejected or timed-out requests to legacy creation. Strict requests require an idempotency key and Workspace scope, excluding parent/Character options and all supplied identity fields (including null). `inherit` requires a positive strict-integer Workspace version; `none` rejects a supplied version. Do not remove legacy null semantics. The proposed read-only `assistant_startup` field and strict-protocol retry boundary require approval before implementation.

- [x] Add `assistant_defaults_explicit_none` to Workspace storage/read contract with current registered migrations for SQLite/Postgres. Clearing sets it, saving a default resets it, and omitted PATCH leaves it unchanged. Legacy null defaults migrate conservatively as explicit opt-out/unknown intent; explicit provisioning can override only after owner confirmation. Do not retrofit schema v49 or skip current registry requirements.
- [x] Require a drained offline maintenance upgrade for incompatible storage changes: stop old API/background/direct DB writers before migration, then restart only compatible binaries. Cached handles are not fenced by the existing initialization-time version guard. Rehearse the cached-writer hazard and upgrade procedure on SQLite/PostgreSQL; do not claim rolling-upgrade or old-binary rollback support.
- [x] Persist startup source and originating Workspace version with conversation identity atomically. Use a dedicated bounded provenance field/object, not generic source/external_ref. Legacy chats retain unknown source. Response/list/resume preserve stored history subject to current origin-visibility redaction; forks record validated lineage without claiming today's default. Sync replacements preserve local provenance only when the resulting normalized binding is equivalent; untrusted imports cannot forge origin. Workspace Sync and cross-server verified provenance transport are not enabled here. Local 2B evidence and merged PR #2963 are above.
- [x] Add strict versioned selection through the existing authenticated resolver while retaining legacy inheritance. Validate Workspace version inside the creation transaction; conflict before inserting when stale. Workspace startup bypasses Sync v2, so use the owner/scope-bound DB receipt for strict-protocol calls. Exact accepted replay retains original identity while its binding is unchanged; changed requests or subsequent binding/scope edits conflict, never undo legitimate edits. Recheck receipts after blocking PostgreSQL locks before evaluating current defaults. Do not advertise retry safety for unchanged legacy callers or reuse expiring asynchronous Workspace operation receipts. Delivered in PR #3041.
- [x] Bound permanent receipt count across each owner's Workspaces, including deleted/invalidated tombstones. The configurable 10,000-receipt default blocks unseen keys, never accepted replay, and deletion cannot recycle keys. Check and insert under owner-scoped transaction serialization; concurrent admissions in different Workspaces and create/delete loops are tested. Delivered in PR #3041.
- [x] Implement Sync/direct mutation and import-authority safeguards with local 2B provenance as one reviewed activation unit in merged PR #2963; no intermediate runtime rollout.
- [x] Deliver receipt invalidation/deletion/capacity plus send-time admission with the 2C route in PR #3041. 2D verifies these safeguards; it is not their first implementation.
- [x] Qualify ordinary-chat prompt precedence and send-time Persona admission with the affected prompt assembly and Workspace conversation tests. Preserve Persona boundaries, exemplars, memory rules and explicit prompt behavior. A saved unusable Persona does not silently fall back.
- [x] Historical Persona integration credential-fixture blocker assessed on 2026-09-27: the source supplied the snapshot-loader override, and both unmodified prompt/memory files passed in the 490-pass baseline. The original design's 13-pass/9-failure result and 22-pass in-memory diagnostic remain historical evidence, not current runtime failure.
- [x] Qualify the server startup/selection matrix: unset/new, explicit Persona, explicit Character, explicit None, inherit/read-only, confirmed read-write, old caller, resumed chat after default edit, revoked Persona, stale Workspace version, concurrent clear, retry after accepted create, fork, and wrong-owner/scope. Inherit read-write only from a currently confirmed saved default. Client-provided provenance is not authority.
- [x] Verify migrations on the registered SQLite/PostgreSQL fixtures and run affected chat/default API suites and touched-code Bandit. The [Stage 2D delivery record](2026-09-29-persona-workspace-stage2d-qualification-plan.md#delivery-closeout-2026-12-01) bounds this evidence to the delivered server contract.
- [ ] Compare Chatbook custom-prompt bypass and supported profile fields during cross-client parity closeout. Verify in Stage 4 that provisioning and backfill preserve explicit None.

## Stage 3: MCP Hub Permission-Profile Parity

**Goal:** Reproduce Chatbook's Workspace policy binding using server-owned MCP Hub authorization.
**Success Criteria:** A visible profile can be bound only by an authorized user; profile changes/deletion apply to later calls; bindings cannot widen effective permissions or bypass Persona confirmations.
**Tests:** Profile reference validation, narrowing, revocation, policy precedence, stale approval, and owner/scope isolation.
**Status:** In Progress. [Issue #1922](https://github.com/rmusser01/tldw_server/issues/1922#issuecomment-6284003840) closed its draft PRD deliverable. [#4442](https://github.com/rmusser01/tldw_server/pull/4442), [#4035](https://github.com/rmusser01/tldw_server/pull/4035), and [#4042](https://github.com/rmusser01/tldw_server/pull/4042) delivered the narrowing evaluator, owner-scoped source reads, and unmounted preview to dev. [Serving verification](2026-12-02-workspace-tool-discovery-revisions.md#before-exposing-preview) and approval of the binding and dispatch contract remain open under TASK-13246. The route, non-null binding writes, and live dispatch remain off.

**2026-12-10 Chatbook source check:** At [Chatbook dev `2fc70869d4`](https://github.com/rmusser01/tldw_chatbook/commit/2fc70869d4672c2f14384a0e037c991d0edef374), the [Console tool override design](https://github.com/rmusser01/tldw_chatbook/blob/2fc70869d4672c2f14384a0e037c991d0edef374/Docs/superpowers/specs/2026-12-05-console-inspector-tool-toggles-design.md) separates per-conversation tool disables from Workspace profiles. Its turn snapshot captures the disabled tool IDs at Send; the design also specifies local-only persistence, fork behavior, and narrowing of child runs. Track this as a separate parity comparison, not a capability delivered by #4042 or a reason to import Chatbook's local IDs or grants. No cross-client runtime check was performed.

**Files and ownership:**
- Contract `Docs/Product/Persona_Tool_Administration_PRD.md` and a focused design under `Docs/Design/` for the #1922 Workspace-binding slice.
- Reuse `tldw_Server_API/app/api/v1/endpoints/mcp_hub_management.py` profile CRUD/visibility helpers and its existing service/DB policy evaluator; do not create a second permission store.
- Narrowing remains in `tldw_Server_API/app/core/Persona/policy_evaluator.py` and MCP Unified admission/execute paths.
- Workspace schema/resolver changes belong in the Stage 2 files; add tests under `tldw_Server_API/tests/Workspaces/` and the existing MCP Hub test suite.

- [ ] Resolve profile identity/lifecycle first: Chatbook local ws-* strings versus server integer profile ids, owner scope, assign authority versus use authority, deleted/disabled profile behavior, revision checks, and mapping for a server-connected Chatbook. Define a server-issued reference; never coerce a local ws-* string into a server id.
- [ ] Specify policy order from the current server evaluator and prove it with cases: server deny + profile allow stays denied; Persona deny stays denied; Persona ask survives remembered profile allow; call caps remain enforced; Workspace move re-evaluates Workspace policy without rebinding Persona identity; pending approval is revalidated after policy revision.
- [ ] Add a read-only effective policy preview that uses the same resolver as enforcement, with hidden tools/profile names redacted. Preview is not grant authority.
- [ ] Activate non-null tool_policy_profile_id only once both reference validation and every affected execution path enforce the binding. Until then writes remain rejected. Stage 3 cannot be marked complete for a schema-only unlock or display-only preview.
- [ ] Run focused authorization and runtime tests, Bandit, and profile deletion/revocation regressions. Link the resulting focused PRs to #1922 and #2950. A separate design review is part of this stage's work, not an untracked deferral.

## Stage 4: Idempotent Persona Provisioning And Backfill

**Goal:** Give explicit Workspaces a reusable user-owned default Persona/profile pair, matching Chatbook's convenience behavior without duplicates or resurrected opt-outs.
**Success Criteria:** Concurrent creation/retry produces one pair; clear wins over delayed provisioning; legacy migration respects prior intent; partially created resources are recoverable; existing chats remain unchanged.
**Tests:** Create, repeat, concurrency, crash between resources, retry, backfill preview/commit, clear race, archive/delete/rename, feature-disabled and policy-denied provisioning.
**Status:** Not Started. Depends on Stages 2 and 3.

**Files:**
- Add `tldw_Server_API/app/core/Workspaces/assistant_provisioning.py` for orchestration.
- Reuse `tldw_Server_API/app/core/DB_Management/chacha/persona_state_store.py` profile creation and MCP Hub profile service; transaction/claim/receipt storage belongs in DB_Management.
- Integrate Workspace create paths in `tldw_Server_API/app/api/v1/endpoints/workspaces.py` and bulk work through existing Jobs APIs/WorkerSDK.
- Add `tldw_Server_API/tests/Workspaces/test_workspace_assistant_provisioning.py` and DB concurrency cases.

- [ ] Define a per-owner/workspace provisioning receipt keyed by the Workspace creation identity, not its display name. Record each resource id before progressing so retry can reuse it. Use existing transactions/unique constraints/CAS, never an in-memory mutex as the multi-worker guarantee.
- [ ] Create a normal Persona with a bounded Workspace-derived name and seed prompt; reference it from defaults. Do not invent a source Character or rename the Persona when the Workspace is renamed. Create the MCP Hub profile through normal ownership/grant checks and keep its initial effective permissions within the already-authorized baseline.
- [ ] Recheck expected Workspace version/opt-out state before binding. If clear/rebind/archive/delete won the race, do not overwrite it. Record orphan resources for cleanup/reuse without deleting a Persona/profile that now has another reference.
- [ ] Add an owner-reviewed backfill preview listing eligible Workspaces and proposed references, then an idempotent Jobs commit path with status/cancel/retry. Legacy null records are not automatic consent. Already-bound and explicit-None records remain untouched unless the owner explicitly requests provisioning for that record.
- [ ] Enable auto-provision only for new explicit owner-controlled Workspaces after the contract is reviewed. Global/fallback contexts and shared-recipient Workspaces stay excluded. Feature-disabled/unavailable provisioning keeps Workspace creation successful but records a visible retryable status; never falsely report an available default.
- [ ] Run DB/provider-mocked concurrency and failure tests, Jobs ownership/idempotency tests, and Bandit. Cross-client tests compare logical outcomes, not local/server id equality.

## Stage 5: Research Workspace Adoption And Parity Closeout

**Goal:** Apply the completed backend contract to new personal Research Workspace conversations in both normal and RAG modes.
**Success Criteria:** First send persists correct identity/provenance before generation, resume preserves it, explicit None works, source restrictions remain enforced, and all parity rows have tested or agreed dispositions.
**Tests:** New/resumed chat, explicit override/None, stale scope, retry, no-source and selected-source normal/RAG behavior, unavailable Persona, memory mode, and cross-client contract cases.
**Status:** Not Started. Depends on the backend gates above; frontend work is a separate reviewed slice.

**Files:**
- Modify `apps/packages/ui/src/components/Option/ResearchWorkspace/ChatPane/index.tsx`.
- Reuse `apps/packages/ui/src/components/Option/ChatWorkspace/WorkspaceChatPanel.tsx` semantics and `apps/packages/ui/src/hooks/useMessageOption.tsx`.
- Modify shared startup in `apps/packages/ui/src/hooks/chat/useChatActions.ts` and `personaServerChat.ts` in that directory; verify `apps/packages/ui/src/hooks/chat-modes/ragMode.ts` and its shared pipeline pass the bound conversation through generation.
- Extend ResearchWorkspace/ChatWorkspace component tests, `apps/packages/ui/src/hooks/chat/__tests__/useChatActions.persona.integration.test.tsx`, and backend Persona conversation integration tests.

- [ ] Wire effective defaults only after Workspace hydration is ready. Preserve explicit choice and persisted identity; send the Stage 2 opt-in resolution/version request rather than presenting a stale inherited label as authority.
- [ ] Ensure the new RAG conversation uses the same Persona startup contract before retrieval/generation. Verify every RAG generation route, including any server-generated answer shortcut, uses the bound Persona context or explicitly disables the unsupported combination with an actionable state. Do not silently generate under a plain assistant while displaying a Persona.
- [ ] Preserve strict selected-source behavior: no evidence/retrieval failure must not fall back to unrestricted general chat. Persona scopes may narrow source access but cannot broaden Workspace/user access.
- [ ] Render inherited/explicit/None/unavailable status from persisted provenance, not equality with today's Workspace default. Test leaving and returning to a Workspace while settings or a send request is in flight.
- [ ] Confirm ordinary global chat, Chat Workspace, temporary chats, and explicit Character selection retain behavior. Shared-recipient Research chat stays governed by #2737 and is not enabled by this stage.
- [ ] Run focused Vitest suites and backend tests, then browser UAT for the affected surface. Record fresh Chatbook/server SHAs and compare the same cases on both. Update the PRD and #2950 with actual evidence; keep any unresolved parity row open, including Stage 3/4 dependencies.

## Historical Cascade Repair Verification Before Stage 2C

TASK-13245.7 is locally complete in commit `e1d05ddca0` on `codex/persona-workspace-cascade-retry` (base dev `35d6dd90d4`). The hard and soft cascade enumeration and soft message-page reads now finish their own PostgreSQL transactions before independent child deletion. Caller transaction rejection and caller settlement, committed native admission closure and residual checks remain unchanged. The repair's task-specific plan is retained in that commit and retired from the active tree after closeout; ADR-050 governs the existing lifecycle.

Fresh verification across 15 affected files: **714 passed, four SQLite-only PostgreSQL driver-case skips, no failures**. Expanded integration passed 633 cases and final lifecycle passed 81 with four known skips. Original failure and multi-page image/partial-progress regression have exact RED/GREEN evidence; an independent observer sees 100 earlier message deletions and closure committed before retry. Ruff, compilation, whitespace and production Bandit pass; test-only B101 assertions are the sole scan findings. Independent review found no production issue, and its coverage gap was addressed. Detailed evidence and logs are in TASK-13245.7 and the [strict-startup refresh](../../Design/2026-09-27-persona-workspace-strict-startup-refresh.md).

At this checkpoint the prerequisite repair was local and had no hosted qualification. Stage 2C and Stage 2D had not yet been delivered. Their later evidence is recorded in the Stage 2 section above. Parent TASK-13245 remains open for provisioning acceptance.

## Verification And Review Checklist

- [x] Before Stage 1, reproduce the recorded 32-pass/1-fail baseline and repair the historical migration fixture without suppressing its assertion.
- [ ] Unit/API tests for a stage go red for the intended behavior before production changes and green afterward. Mock LLM/network work; use existing SQLite/PostgreSQL fixture infrastructure.
- [ ] Preserve production-path test coverage: ordinary chat memory tests are not evidence that Research Workspace RAG memory already works.
- [ ] Each runtime PR runs touched-scope Bandit and focused regressions, with exact results attached to its Backlog task. No production-code scan is needed for this documentation-only planning PR.
- [ ] Verify tests for malformed payloads assert private values are absent from logs and effective responses.
- [ ] Review idempotency across the entire multi-resource operation; a stable job id or a single once-per-database flag alone does not prove provisioning is retry safe.
- [ ] Refresh the parity matrix and link PR evidence. Stage 5 cannot close gaps merely because they have future trackers.

## Assessment Self-Review

Reviewed against #2950 and the existing PRD: reference ownership, explicit None, precedence, read-write confirmation, prompt/RAG semantics, provisioning, profile ids/authority, sharing boundaries, and latest-dev refresh are assigned above. Review corrections incorporated: explicit None must precede provisioning; legacy null cannot prove opt-in; the RAG branch must preserve identity; corruption must survive DB normalization as a diagnostic; retry must preserve accepted resolution; permission binding must not be confused with permission grants. Detailed policy and multi-resource provisioning contracts are stage deliverables, not pre-approved runtime changes.
