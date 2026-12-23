# Chat Macros ACP Retention Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute ACP-selected macro branches in restricted child runtimes, stop
them after each attempt, and reopen retained history and lineage in fresh
owner-authorized interactive runtimes.

**Architecture:** Extend existing macro branch references; ACP remains transcript
authority. A focused shared lifecycle service controls durable operation fencing,
capture, authorization, reservations and verified teardown. Jobs owns execution
and reconciliation; API/worker processes route to one authenticated runtime owner.

**Tech Stack:** Existing FastAPI/Pydantic, ACP SQLite persistence, ChaChaNotes
SQLite/PostgreSQL, Jobs WorkerSDK, asyncio, Go tldw-agent/Sandbox, shared React/
Zustand UI, pytest/Hypothesis and Vitest. No new dependency is planned.

**Spec:** [Approved design](../../Design/2026-09-27-chat-macros-acp-retention-design.md)
and [Accepted ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).

**Tracking:** TASK-13379. Written-spec/ADR approval: 2026-09-27. Task 1 is offline
only; no live execution or runtime certification has taken place.

## Global Constraints

- "Temporary is the default."
- "ACP is the conversation authority; macro tables must not become a second full transcript store."
- "Reopening means a fresh runtime with saved conversation context."
- "Restore only supported conversation text and minimal lineage."
- "Background macro children remain prompt-only in this slice, matching the existing macro capability restriction."
- "There is at most one in-flight prompt per linked ACP session, across Jobs workers, API processes and browser tabs."
- "A lease expiring is not proof that the previous agent stopped."
- "A prompt result alone is not evidence that its event stream has been fully drained."
- "Periodic maintenance is physical reclamation, not the authorization boundary."
- "Generic ACP forks of macro-linked sessions are unsupported in this slice."
- "A negative retention window disables age-based purge only; it never disables these capacity checks."
- Positive finite owner/global history-byte, copy-count and receipt caps are
  mandatory; missing/zero/unlimited settings deny linked admission.
- No restored filesystem/tool/native checkpoint state, remembered approvals,
  general retained-fork registry, foreground macros or scheduled-agent bypass.
- Required ACP never silently executes chat-native. `auto` fallback is pre-launch
  only and cannot bypass privacy/storage admission.
- Linked REST/WS/worker prompts require stable caller keys. Unknown enqueue/create/
  dispatch/stop never permits blind retry or lease-based capacity release.
- Current owner/persona/workspace/token-scope and Resource Governor checks apply.
  Service cleanup after deletion/revocation is receipt-bound and stop-only.
- Preserve ordinary unlinked ACP prompt/fork behavior and immutable macro output.
- SQL stays in DB_Management; migrations use existing schema version mechanisms.
- Update Backlog before edits. Use TDD, scoped lint, project-venv Bandit and
  self-review before code commits; never bypass hooks/tests/required CI.
- Stop after three failed attempts on an issue, document evidence and reassess.
- The implementation PR requires its own human-written Change Summary; the
  already-merged v1.1 summary does not satisfy that future gate.

---

## Baseline And File Boundaries

Reuse `/Users/macbook-dev/Documents/GitHub/tldw_server2/.worktrees/chat-macros-v1-1`,
branch `codex/chat-macros-acp-retention`. Planning baseline is `3e31e2484e`;
`origin/dev` has advanced. Before execution, inspect status, fetch dev and rebase
only a clean branch. Preserve user changes, record the resulting SHA and re-read
AGENTS.md. Do not reserve stale schema versions or trust old runtime evidence.

Follow these three existing patterns:

1. `core/Chat_Macros/repository.py`, `executor.py`, `jobs.py`: owner-bound branches,
   frozen run input, WorkerSDK and idempotent immutable postback.
2. `core/DB_Management/ACP_Sessions_DB.py` and
   `services/admin_acp_sessions_service.py`: versioned shared transcript persistence,
   bootstrap/lineage and async store wrappers.
3. `core/DB_Management/chacha/native_fork_store.py` and
   `core/Jobs/operations/sqlite/idempotency.py`: fenced lifecycle and scoped
   active/archive lookup. Borrow patterns, not native fork storage/APIs.

Backend paths below are relative to `tldw_Server_API/app/`; tests, Docs, tools and
apps paths are relative to repository root. New file names are planned interfaces,
not claims that implementations already exist.

| Boundary | Responsibility |
| --- | --- |
| New `core/Agent_Client_Protocol/macro_runtime_eligibility.py` | Exact trusted profile/evidence fingerprint; no automatic certification |
| New `core/Agent_Client_Protocol/owner_transport.py` | Bounded authenticated control to one owner/epoch; no runtime mesh |
| New `core/Agent_Client_Protocol/linked_models.py` | Strict source-cut, receipt, prompt, evidence and capacity contracts |
| New `core/Agent_Client_Protocol/linked_capture.py` | Stable event identity, bounded capture and stream barrier |
| New `core/DB_Management/acp_linked_store.py` | Linked receipts/claims, reservations, activity and guarded history transactions |
| New `services/acp_linked_session_service.py` | Shared authorize/admit/prompt/stop/reconcile operations |
| New `core/Chat_Macros/acp_branch_runner.py` | Macro attempt adapter over lifecycle; no worker HTTP calls |
| New `core/Chat_Macros/acp_restore.py` | Branch restore admission, Job correlation and sanitized projection |
| Existing ACP/Go/Sandbox | One measured adapter's restrictions/control handles/stop evidence |
| Existing macro parser/models/repository/executor/jobs | Retention presence, actual strategy dispatch and fenced references |
| Existing API/RG policies | Governed restore/status, linked prompt/read/maintenance and fork denial |
| Existing shared UI service/store/hook/drawer/settings | Server-ID navigation, polling, retry keys and cache/fork restrictions |

Do not wholesale-split the large ACP route file or create a second transcript DB.
Keep route changes as thin delegates to the focused service.

### Stage Checkpoints

| Stage | Tasks | Success Criteria | Status |
| --- | --- | --- | --- |
| 1: Real Runtime Feasibility | 1-2 | One actual pinned profile proves isolation, cross-process control, bootstrap/capture/barrier and child-only teardown | Complete (Stage 1 proof passed on pinned Linux arm64 Landlock candidate; Stage 2 not started) |
| 2: Durable Lifecycle And Capacity | 3-4 | Migrations, fences, receipts, finite storage/runtime reservations and safe GC survive races/restarts | Complete (Tasks 3 and 4 passed; Stage 3 not started) |
| 3: Prompt Capture And Macro Execution | 5-6 | Linked ingress is idempotent; ACP attempts genuinely execute and finalize without unsafe retries | Complete (Tasks 5 and 6 passed; Stage 4 not started) |
| 4: Governed Restore And Reads | 7-8 | Reopen converges; auth/expiry guards all linked content; generic forks deny | Complete (Tasks 7 and 8 passed; Stage 5 not started) |
| 5: UI And Release Verification | 9-10 | Server-backed multi-cycle continuation, fault/security/contract/browser checks pass | Complete (Tasks 9 and 10 passed; awaiting PR merge & Linux re-certification before production enablement) |

Update stage status incrementally. Stage 1 is a stop/review gate: zero eligible
profiles is not completion, and later work cannot silently build around failed
feasibility. Tasks are reviewable units, not permission for simultaneous edits to
shared schema/lifecycle files.

## Stage 1: Real Runtime Feasibility

**Goal:** Prove the bounded runtime/control/isolation path before broad product work.
**Tests:** Profile invalidation, denied RPC/process/egress attempts, separate Jobs/
API processes, stream-only text, bootstrap, owner loss and scoped stop.
**Status:** Complete (Task 1 and Task 2 passed; Stage 1 stop gate respected, Stage 2 not started).

### Task 1: Pin A Candidate And Add Offline Eligibility

**Files:**
- Create: `core/Agent_Client_Protocol/macro_runtime_eligibility.py`.
- Create: `core/Agent_Client_Protocol/linked_models.py` (typed error only initially).
- Create: `tldw_Server_API/tests/Chat_Macros/integration/test_acp_runtime_proof.py`.
- Create: `Docs/Development/CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md`.

**Interfaces:**
- Consumes existing ACP registry/certification metadata and actual command version/
  help output. Choose one installed concrete profile, not `custom` or stub.
- Produces strict `MacroRuntimeProfile` with nonempty strings `profile_key`,
  `agent_version`, `runner_version`, `backend`, `launch_fingerprint`, `proof_ref`
  and `verified_checks: frozenset[str]`.
- Produces `build_launch_fingerprint(...) -> str` binding profile, agent/runner
  versions, backend and a trusted complete launch-config fingerprint. The output
  is exactly 64 lowercase SHA-256 hex characters. An absent or unknown input is
  unavailable, not a default.
- Produces `is_macro_runtime_eligible(profile: MacroRuntimeProfile | None,
  actual_launch_fingerprint: str) -> bool`, which rejects non-digests even if values
  match; `LinkedACPError(code: str)` exposes only `runtime_unavailable` in Task 1
  and rejects other codes without echoing them.
- Required checks: `cross_process_control`, `prompt_only`, `process_io_isolation`,
  `egress_isolation`, `turn_barrier`, `history_bootstrap`, `scoped_teardown`,
  `owner_loss`, `parent_isolation`. Only trusted server config/reviewed evidence
  supplies profiles; browser/YAML hints cannot certify them.

- [x] **Step 1: Add red eligibility tests.**

```python
from tldw_Server_API.app.core.Agent_Client_Protocol.macro_runtime_eligibility import (
    is_macro_runtime_eligible,
)

def test_eligibility_rejects_snapshot_hint():
    assert is_macro_runtime_eligible(None, "0" * 64) is False
```

Test changed agent/runner/config fingerprint, each missing required check,
matching non-digests and unknown error codes. Unknown versions/configurations
are unavailable, not permissive defaults.

- [x] **Step 2: Run the red slice in the project venv.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros/integration/test_acp_runtime_proof.py -q
```

Expected initial failure: missing new module/function. Resolve unrelated dependency
collection errors before accepting a meaningful red/green cycle.

- [x] **Step 3: Implement strict offline eligibility and launch fingerprint.**

```python
REQUIRED_CHECKS = frozenset({
    "cross_process_control", "prompt_only", "process_io_isolation",
    "egress_isolation", "turn_barrier", "history_bootstrap",
    "scoped_teardown", "owner_loss", "parent_isolation",
})

def is_macro_runtime_eligible(profile, actual_launch_fingerprint):
    return bool(
        isinstance(profile, MacroRuntimeProfile)
        and isinstance(actual_launch_fingerprint, str)
        and re.fullmatch(r"[0-9a-f]{64}", actual_launch_fingerprint)
        and profile.launch_fingerprint == actual_launch_fingerprint
        and REQUIRED_CHECKS <= profile.verified_checks
    )
```

Use the typed signature above and Pydantic field validation. Test each missing
proof check and changed profile/agent/runner/backend/config fingerprint. This
offline predicate does not load reviewed profiles, run a child, or certify an
adapter. No public linked dispatch or retained-session UI is enabled in Stage 1.

- [x] **Step 4: Inventory the concrete local candidate and record prerequisites.**

```bash
source .venv/bin/activate
python Helper_Scripts/Testing-related/acp_certification_smoke.py --agent-profile "$ACP_AGENT_PROFILE" --format json
```

Set `ACP_AGENT_PROFILE` to an installed concrete trusted registry profile. Record
measured binary/adapter/backend values where available and explicitly mark
unmeasured runner version, tool-disable configuration, isolated workspace/provider
assumptions and owner transport as prerequisites. Do not download/register arbitrary
executables or infer flags. Existing compatibility matrix evidence is not macro
restriction proof. Record environment variable names only, never secret values/text.

- [x] **Step 5: Green eligibility tests, scoped lint/security and commit.**

Task 1 offline inventory (2026-09-27): `opencode` 1.15.7 is installed and its
native ACP entrypoint is in the trusted registry. The configured host runner has
no verified prompt-only process/egress isolation or cross-process owner transport;
its version is source-declared, not measured from a launch. See
`Docs/Development/CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md`. These are explicit
Task 2 prerequisites, not a Task 1 proof claim. Do not advance Stage 1 or enable
linked dispatch until a real candidate passes all nine checks.

Task 1 review verification (2026-12-04): Python 3.12.13 RED selected seven cases
(six matching non-digests and one unknown code); all failed as expected.
The offline proof and ACP adapter tests then reported 47 passed (43 proof, 4
adapter; six warnings). Ruff format/check, Bandit (Python 3.11.13; B101 excluded
only for test assertions) and Git whitespace checks passed. This commit contains
only offline modules/tests/inventory, TASK-13379 and plan progress:
`test(chat-macros): add offline ACP eligibility gate (TASK-13379)`.

ADR check: no new ADR required; the offline preflight does not change the
runtime ownership or retention rules governed by [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).

### Task 2: Prove Owner Routing, Restrictions And Turn Capture

**Files:**
- Create: `core/Agent_Client_Protocol/owner_transport.py`, `linked_capture.py`.
- Modify: `core/Agent_Client_Protocol/sandbox_runner_client.py`, `stream_client.py`.
- Modify if used by the measured candidate: `core/Sandbox/streams.py`,
  `tools/tldw-agent/internal/acp/runner.go`, `runner_test.go`, `terminal_test.go`.
- Modify: `services/chat_macros_jobs_worker.py` (process-lifetime owner service).
- Create: `tldw_Server_API/tests/Agent_Client_Protocol/test_acp_owner_transport.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/acp_proof_helpers.py`.
- Modify: `Helper_Scripts/Testing-related/acp_certification_smoke.py`.
- Modify: Task 1 tests/evidence document.

**Interfaces:**
- Consumes Task 1's candidate inventory, eligibility model, typed error and
  adapter create/prompt/cancel/close; no runtime is yet certified.
- Produces `run_runtime_proof(profile_key: str, evidence_path: Path) -> dict[str,
  bool]` using an isolated ACP DB/workspace, one child at a time and finite
  buffers. Persist scoped non-sensitive create/control handles before prompting
  and verify teardown on all exits; uncertain creation must reconcile, not
  relaunch. Fake transport tests cannot produce a proof PASS.
- Produces strict `OwnerCommand`: owner/session/generation/epoch, operation ID,
  supported method, bounded params and short-lived delegated authorization.
- Async `OwnerTransport.request(command: OwnerCommand) -> dict[str, object]`
  returns typed stale-epoch/inaccessible-owner/unsupported-method errors.
- `OrderedTurnCapture(max_bytes: int).accept(event_identity: tuple[int, int],
  text: str) -> bool`; `finish(barrier_sequence: int) -> str` raises on integrity
  failure. Identity is owner epoch/sequence, assigned before fanout.
- Regression `FakeLinkedRuntime`: `dispatch_count`, `created_session_ids`,
  `closed_session_ids`, `fail_close: bool`; implements async
  `request(command: OwnerCommand) -> dict[str, object]` with create/prompt/cancel/
  close/lookup responses and explicit event/barrier injection. Inject it through
  the same transport interface; it cannot supply real proof evidence.

- [x] **Step 1: Add red duplicate-event/barrier and process routing tests.**

```python
from tldw_Server_API.app.core.Agent_Client_Protocol.linked_capture import OrderedTurnCapture

def test_repeated_text_is_not_deduplicated_by_content():
    capture = OrderedTurnCapture(max_bytes=64)
    capture.accept((1, 1), "ha")
    capture.accept((1, 2), "ha")
    capture.accept((1, 2), "ha")
    assert capture.finish(barrier_sequence=2) == "haha"
```

Separate OS process tests cover forged/expired delegation, another owner/session,
stale epoch, bounded-frame overflow, owner loss and attach without create/initialize.
Recorder and browser consumers do not compete for a destructive queue.

- [x] **Step 2: Run red transport tests.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Agent_Client_Protocol/test_acp_owner_transport.py -q
```

- [x] **Step 3: Implement one bounded measured topology and restriction hooks.**

Reuse authenticated bidirectional control if the chosen adapter already has it.
Otherwise the first bounded candidate is a same-host worker-owned Unix-domain
socket using asyncio/stdlib: private directory/socket permissions, symlink denial,
length-prefixed bounded frames and timeouts. No network listener, client-supplied
socket paths, pickle, general mesh or transparent unsupported-host fallback.

Use existing AuthNZ principal/policy checks with separate short-lived audience-bound
internal delegation. Raw user IDs are not authority. Current scope is checked at
ingress and owner; stop-only service commands have distinct receipt-bound scope.
If safe delegation cannot fit this boundary, split a prerequisite instead of
inventing another login system or trusting the internal address.

```python
def accept_owner_command(command, persisted_owner):
    if (command.owner_id, command.epoch) != (
        persisted_owner.owner_id, persisted_owner.epoch
    ):
        raise LinkedACPError("stale_owner_epoch")
    if command.method not in {
        "create", "lookup", "prompt", "cancel", "close", "permission", "updates"
    }:
        raise LinkedACPError("unsupported_owner_command")
```

This predicate supplements authorization, receipt/generation and frame bounds.
Persist operation identity/owner/epoch through the existing adapter control-record
boundary; lost create must be locatable by operation identity. Create requires an
admitted receipt and current launch authority; lookup exposes only receipt-scoped
sanitized lifecycle metadata. Stop-only delegation permits neither create nor
content reads. Owner routing never re-initializes an
existing connection. The owner lives for the worker process, not one handler:
reopen Job completion must not destroy an interactive runtime. Worker shutdown
attempts scoped stop and preserves uncertain cleanup handles.

Enforce background prompt-only against downstream Go RPCs, agent-local tools/
direct process I/O and sandbox egress. No writable host mount, arbitrary subprocess
or unapproved MCP access. Narrowly allow provider traffic/runtime assets. Test real
denied filesystem/search/git/terminal requests and agent bypass attempts, not model
obedience. Interactive new turns use current normal ACP policy. Require a real
owner-side end-of-turn barrier; an empty queue or prompt result is not a barrier.

- [x] **Step 4: Run the actual cross-process proof and impacted Go tests.**

Add smoke options `--macro-runtime-proof` and `--evidence-output`, invoking this
task's proof function. Run in the project venv:

```bash
source .venv/bin/activate
python Helper_Scripts/Testing-related/acp_certification_smoke.py --agent-profile "$ACP_AGENT_PROFILE" --macro-runtime-proof --run --evidence-output /tmp/task13379-acp-proof.json
python -m pytest tldw_Server_API/tests/Agent_Client_Protocol/test_acp_owner_transport.py -q
```

When Go is touched, run `go test ./internal/acp/...` and
`scripts/verify-local-build.sh` in `tools/tldw-agent`. Actual evidence covers Jobs
create/API attach, permission control, capture without UI, bootstrap once, scoped
cancel/close/resource teardown, owner loss/stale epochs and usable parent.
Unavailable prerequisites are BLOCKED, not skips converted to PASS.

- [x] **Step 5: Review, security-check, commit and STOP at the proof gate.**

Run scoped Ruff/Bandit, gofmt/tests where touched and diff checks. Commit:
`feat(acp): prove scoped macro runtime owner control (TASK-13379)`.
Record exact profile/versions/fingerprint and all nine measured checks. At least
one real profile must pass before Stage 2. If not, document failure and split/review
the bounded prerequisite; do not broaden infrastructure or call zero profiles done.

2026-12-04 Stage 1 completion (commit `70acc1830f`): `TASK-16031` qualified the
pinned Linux arm64 Landlock candidate (`opencode 1.19.6`, `tldw-agent-acp 0.1.0`,
`docker_linux_arm64_landlock`, Landlock ABI 8 + `--network none`, 16/16 negative
and positive canaries verified). The integrated Jobs + AuthNZ API proof
(`acp_certification_smoke.py --agent-profile opencode --macro-runtime-proof --run`)
exited `0` with `stage1_verified`, `launch_fingerprint`
`a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27`, all nine
required checks `true`, and all 42 direct observations `true`. Independent
review and verification passed (558 Python tests, Go tests/vet/local build,
Ruff, Bandit 0 findings, and clean `git diff --check`). ADR check: no new ADR
required; [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md)
governs. Hard stop respected: no production profile/route enabled and Stage 2
is Not Started. See the
[runtime proof record](../../Development/CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md)
for exact digests and measured results.

## Stage 2: Durable Lifecycle And Capacity

**Goal:** Persist recoverable operations and bounded content without cross-store races.
**Tests:** Migration parity, competing connections, monotonic references, receipt
conflicts/replay, finite admission, unknown runtime slots, disabled age purge and GC.
**Status:** Complete (Task 3 and Task 4 passed; Stage 3 not started).

### Task 3: Add Linked Contracts, Claims And Branch References

**Files:**
- Modify: `core/Agent_Client_Protocol/linked_models.py`.
- Create: `core/DB_Management/acp_linked_store.py`.
- Modify: `core/DB_Management/ACP_Sessions_DB.py`, `ChaChaNotes_DB.py`.
- Modify: `core/Chat_Macros/models.py`, `repository.py`.
- Create: `tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_store.py`.
- Modify: `tldw_Server_API/tests/Chat_Macros/unit/test_macro_repository.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/conftest.py` (linked fixtures).

**Interfaces:**
- Consumes measured owner/epoch/operation identity and capture IDs from Stage 1.
- Strict models: `BranchRef(user_id: int, run_id: str, branch_id: str)`,
  `SourceCut(session_id: str, message_index: int, fingerprint: str)`,
  `OperationReceipt(receipt_id: str, branch: BranchRef, generation: int,
  kind: Literal["create", "prompt", "reopen", "stop"],
  state: Literal["pending", "completed", "recovery_required"],
  session_id: str | None, turn_id: str | None,
  input_fingerprint: str, job_key: str | None)`.
- `StopEvidence(operation_id: str, runtime_stopped: bool,
  resources_destroyed: bool, not_created: bool)`.
- `ACPLinkedStore(db: ACPSessionsDB)` synchronous methods:
  `claim_operation(branch: BranchRef, expected_generation: int,
  expected_history_revision: int, key: str, kind: str,
  input_fingerprint: str) -> OperationReceipt`;
  `get_operation(branch: BranchRef, key: str, kind: str) -> OperationReceipt | None`;
  `get_operation_by_id(receipt_id: str) -> OperationReceipt | None`;
  `record_runtime(receipt_id: str, session_id: str, owner_id: str, epoch: int) -> None`;
  `mark_stop(receipt_id: str, evidence: StopEvidence) -> bool`.
- Repository CAS: `advance_acp_head(run_id: str, branch_id: str,
  expected_generation: int, expected_history_revision: int,
  session_id: str, receipt_id: str) -> bool`.

- [x] **Step 1: Add red persisted replay/reference tests.**

```python
def test_reopen_claim_replays_after_connection_restart(tmp_path):
    filename = str(tmp_path / "acp.db")
    branch = BranchRef(user_id=7, run_id="run-1", branch_id="branch-1")
    db = ACPSessionsDB(db_path=filename)
    first = ACPLinkedStore(db).claim_operation(branch, 0, 0, "open-1", "reopen", "input-v1")
    db.close()
    restored = ACPSessionsDB(db_path=filename)
    try:
        replay = ACPLinkedStore(restored).claim_operation(branch, 0, 0, "open-1", "reopen", "input-v1")
        assert replay.receipt_id == first.receipt_id
    finally:
        restored.close()
```

Import these types from the new modules. Test conflicting input, independent
connections, stale writer/generation, failed creates consuming generation and
generic status upsert preserving original/latest/cleanup references. Test SQLite
and ChaChaNotes PostgreSQL migration parity using existing repo fixtures.

- [x] **Step 2: Run red DB/repository tests.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_store.py tldw_Server_API/tests/Chat_Macros/unit/test_macro_repository.py -q
```

- [x] **Step 3: Implement versioned schemas and receipt-first transactional claims.**

ACP holds linked origin/activity, minimal branch-generation fence, receipts and
reservations. Macro records hold original child/latest head/root lineage/history
revision/intent and sanitized projections. No transcript duplication or sensitive
control payload. Use current migration versions after rebase; planning observed
ACP 16 and ChaChaNotes SQLite 72/PostgreSQL 76, not reserved numbers.

Within the DAO, use configured thread-local connections and explicit write
transactions/rollback. First replay owner-bound key/input, then compare generation/
revision; admitted create advances generation before enqueue even if later fails.
Receipt/fence update is atomic in ACP. Macro projection/head changes use monotonic
CAS and cross-store reconciliation; no assumed distributed transaction.

```python
def replay_or_conflict(existing, fingerprint):
    if existing.input_fingerprint != fingerprint:
        raise LinkedACPError("idempotency_input_conflict")
    return existing
```

Add nullable references/defaults; backfill only verified owner/state/transcript.
Legacy retained boolean alone is not Saved. Preserve root lineage without ancestor
payload and cleanup handles after owner/run deletion. Stale epoch cannot update
newer receipts/heads. First authorized claim initializes its branch fence.

- [x] **Step 4: Green races/migrations and shared fixture setup.**

`conftest.py` provides `linked_db`, `linked_store`, `fake_runtime`, `branch_ref`,
`linked_service`, `active_linked_session`. Use a real temp ACP DB/receipt, owner 7,
finite limits, injected clock/current authorizer and Task 2 fake. Seed via DAO,
not raw table mutations. `active_linked_session` exposes session ID/generation;
Task 5 completes service construction before its tests use these fixtures.

- [x] **Step 5: Scoped lint/Bandit/self-review and commit.**

Commit: `feat(acp): persist fenced macro lifecycle receipts (TASK-13379)`.
Include both migration backends and task/plan progress; no unrelated native fork edits.

### Task 4: Reserve Storage/Runtime Capacity And Reclaim Safely

**Files:**
- Modify: linked store/models, `ACP_Sessions_DB.py`, `core/Agent_Client_Protocol/config.py`.
- Modify: `services/admin_acp_sessions_service.py`, admin ACP close route.
- Create: `tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_capacity.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/property/test_acp_lifecycle_properties.py`.

**Interfaces:**
- `LinkedCapacityLimits`: positive finite integer owner/global history bytes,
  copies, receipts and applicable runtime slots; finite positive `receipt_replay_seconds`.
- `reserve_capacity(receipt_id: str, history_bytes: int, copies: int,
  receipts: int, runtime_slots: int, limits: LinkedCapacityLimits) -> None`;
  `capacity_usage(user_id: int) -> dict[str, int]`;
  `reclaim_completed_receipts(now: datetime) -> int`;
  `reclaim_history(now: datetime, reconciled_heads: set[str]) -> int`.
- `can_release_runtime_slot(evidence: StopEvidence) -> bool` in linked_models.

- [x] **Step 1: Add red cap/teardown/replay tests.**

```python
@pytest.mark.parametrize("invalid", [0, -1, None])
def test_invalid_history_cap_denies_admission(invalid):
    with pytest.raises(ValueError):
        LinkedCapacityLimits(
            owner_history_bytes=invalid, global_history_bytes=4096,
            owner_copies=2, global_copies=4, owner_receipts=8, global_receipts=16,
            owner_runtime_slots=1, global_runtime_slots=2, receipt_replay_seconds=60,
        )
```

Test two connections competing for last owner/global slot, reservation replay,
ordinary active count without duplicate linked charge, creating/stopping/unknown
slots after restart/lease expiry/DB close/history purge. `None`, terminal receipt
projection or runtime stopped without resource teardown cannot release capacity.

- [x] **Step 2: Run red capacity tests.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_capacity.py -q
```

- [x] **Step 3: Implement atomic reservations and stop-intent maintenance.**

Reserve serialized copy bytes + bounded turn growth, receipt/cleanup space and
runtime slot in one ACP transaction before create. Count all active/temporary/
superseded/pending-cleanup copies; idempotent replay charges no second reservation.
Startup reconciles accounting before new linked admission. Lowered caps block
growth, not promised-history eviction. Overflow cancels/stops and marks bounded
partial history unavailable, never trims it into Saved.

```python
def can_release_runtime_slot(evidence):
    return evidence.not_created or (
        evidence.runtime_stopped and evidence.resources_destroyed
    )
```

Validate matching owner/operation/epoch evidence first. Linked TTL/duration/budget/
admin close writes intent and delegates to Task 5 stop; no DB-only teardown or
swallowed failure. Land final route wiring with Task 5, never a permissive temporary
stub. Do not change unrelated unlinked maintenance.

GC only stopped/unreferenced/reconciled superseded content; lineage IDs do not pin
payload. Completed receipt GC requires terminal generation, verified teardown,
reconciled refs and replay-window expiry. Pending/recovery receipts never age out;
stale generation rejects old requests after GC. Use bounded Jobs batches, no new
per-branch timer/scheduler. History purge does not release uncertain runtime slots.

- [x] **Step 4: Green concurrency/GC and property tests.**

```python
@given(st.lists(st.sampled_from(["lease_expired", "db_closed", "history_purged"])))
def test_metadata_events_never_prove_teardown(events):
    evidence = StopEvidence(
        operation_id="op-1", runtime_stopped=False,
        resources_destroyed=False, not_created=False,
    )
    for event in events:
        assert event in {"lease_expired", "db_closed", "history_purged"}
        assert can_release_runtime_slot(evidence) is False
```

Import Hypothesis and linked types/predicate. This supplements real DB race tests;
Task 10 adds a stateful model over actual transitions, not only pure predicates.

- [x] **Step 5: Security/format review and commit.**

Commit: `feat(acp): reserve teardown-aware macro capacity (TASK-13379)`.
Checkpoint Stage 2 after migrations, fences, accounting and GC pass; partial
maintenance integration must not enable public linked creation.

Stage 2 completion verification (2026-12-22): Landed on branch
`feat/chat-macros-acp-stage2` from `origin/dev` (`b2cc4bcd42d`) using current
schema versions (`ACP_Sessions_DB` v21 including `linked_teardown_verified` and
`replay_window_seconds`, `ChaChaNotes` SQLite v105 / PostgreSQL v111 with
updated structure pins and `Docs/Database_Migrations.md`). Verified with fresh
Python 3.12 runs (`485 passed` across ACP, Chat Macros unit/property/integration,
and ChaCha structure pins; `3 passed, 0 skipped` on live PostgreSQL v110->v111
and SQLite v104->v105 migration parity), Ruff, project-venv Bandit, and
`git diff --check`. Public linked creation/dispatch remains disabled and
`config.txt` retains no default positive linked capacity caps.
ADR check: no new ADR required; governed by [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).
Stage 3 handoff: Task 5 must update `agent_client_protocol.py` budget
enforcement (`check_and_enforce_budget`) to branch on `linked_run_id` and route
through `store.request_linked_session_stop` rather than direct `close_session`.

## Stage 3: Prompt Capture And Macro Execution

**Goal:** Linked macro/interactive prompts share one replay-safe lifecycle.
**Tests:** Completed lost-ack retry, competing ingress, bootstrap/barrier/partial
capture, unsafe retry suppression, source-cut and retention-presence semantics.
**Status:** Complete (Task 5 and Task 6 passed; Stage 4 not started).

### Task 5: Share Idempotent Prompt, Capture And Verified Stop

**Files:**
- Create: `services/acp_linked_session_service.py`.
- Modify: linked models/capture/store and maintenance from Task 4.
- Modify: `api/v1/schemas/agent_client_protocol.py` and linked REST/WS prompt/cancel/
  close/permission paths in `api/v1/endpoints/agent_client_protocol.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/unit/test_acp_linked_service.py`.
- Modify: `tldw_Server_API/tests/Agent_Client_Protocol/test_acp_websocket.py`.

**Interfaces:**
- `ACPLinkedSessionService(store: ACPLinkedStore, runtime: OwnerTransport,
  authorizer: Callable[[int, BranchRef, str | None, str], Awaitable[None]],
  clock: Callable[[], datetime], limits: LinkedCapacityLimits)`.
- Async `create_child(user_id: int, receipt_id: str, source_cut: SourceCut,
  *, mode: Literal["background", "interactive"]) -> OperationReceipt` consumes
  an already-claimed create/reopen receipt. It validates owner/branch/generation,
  measures the current eligible profile and rebuilds current effective policy,
  reserves capacity, copies the frozen prefix in ACP storage and invokes one
  receipt-bound owner create. Both macro attempts and restore Jobs use it; replay
  never allocates again. Unknown creation retains its identity/slot for reconcile.
- Async `prompt(user_id: int, session_id: str, generation: int, key: str,
  prompt: list[dict[str, str]]) -> OperationReceipt`;
  `stop(user_id: int | None, session_id: str, generation: int,
  operation_id: str, reason: str) -> StopEvidence`;
  `get_prompt_receipt(user_id: int, session_id: str, generation: int,
  key: str) -> OperationReceipt | None`; `reconcile(operation_id: str) -> OperationReceipt`.
- `canonical_prompt_fingerprint(prompt: list[dict[str, str]]) -> str`;
  async `read_linked_history(user_id: int, session_id: str) -> list[dict[str, str]]`.
  Rich/tool blocks fail explicitly; supported role/text inputs normalize before hash.

- [x] **Step 1: Add red completed-retry and conflicting-input tests.**

```python
@pytest.mark.asyncio
async def test_completed_prompt_retry_never_dispatches_again(
    linked_service, active_linked_session, fake_runtime
):
    args = dict(
        user_id=7, session_id=active_linked_session.session_id,
        generation=active_linked_session.generation, key="turn-1",
        prompt=[{"role": "user", "content": "Continue"}],
    )
    first = await linked_service.prompt(**args)
    second = await linked_service.prompt(**args)
    assert (first.receipt_id, fake_runtime.dispatch_count) == (second.receipt_id, 1)
```

Test different-key intentional identical turns, conflicting/missing/malformed keys,
REST/WS/worker convergence, concurrent tabs, close/cancel during dispatch/drain,
unknown bootstrap outcome, partial/double/repeated/late/gapped/rich/overflow events.

- [x] **Step 2: Run the red prompt/WS slice.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros/unit/test_acp_linked_service.py tldw_Server_API/tests/Agent_Client_Protocol/test_acp_websocket.py -q
```

- [x] **Step 3: Implement authorize/replay/claim/dispatch/barrier/persist ordering.**

```python
def canonical_prompt_fingerprint(prompt):
    payload = json.dumps(prompt, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
```

After validating current auth, replay existing key/input before new admission,
including after the claim released. Receipts store outcome/references/fingerprint,
not copied prompt/transcript. Missing linked keys fail before recording/dispatch;
ordinary sessions keep their compatible optional schema fields.

Claim bootstrap with the turn; recorder owns bounded ordered events independently
of browser polling. Persist only new turns, hold claim through terminal barrier/
drain/durable outcome, and mark bootstrap consumed only after successful capture.
First prompt rechecks expiry/current config; failure/unknown outcome requires stop/
reconcile before fresh restore. Receipt polling never dispatches or rebinds a closed
session request to a newer runtime. Content references still pass expiry/access.

Stop records intent first, denies new turns, invokes current owner cancel/drain/
close and requires positive session/resource teardown before release. Stop-only
authority survives revoke/delete but cannot read/launch. Unknown outcomes retain
handles/claims/capacity. Stale workers cannot clear newer intent or claims.
The injected authorizer resolves current AuthNZ principal/scope, not just a raw
user ID; receipt-bound cleanup uses separate stop-only delegation. Creation and
prompt callbacks never receive that cleanup authority as an alternate login.

- [x] **Step 4: Green lost-ack, restart and maintenance tests.**

Complete Task 3 service fixtures. Assert stable turn IDs/outcomes through restart,
completed receipt GC only after terminal generation/teardown, no native prompt
regression, and Task 4 linked TTL/duration/budget/admin paths use verified stop.

- [x] **Step 5: Scoped Ruff/Bandit/self-review and commit.**

Commit: `feat(acp): serialize idempotent linked prompts and teardown (TASK-13379)`.

### Task 6: Wire Actual ACP Macro Dispatch And Frozen Retention

**Files:**
- Create: `core/Chat_Macros/acp_branch_runner.py`.
- Modify: `core/Chat_Macros/acp_adapter.py`, `branch_runner.py`, `executor.py`,
  `jobs.py`, `parser.py`, `settings.py`, `models.py`, `context_snapshot.py`.
- Modify: `api/v1/endpoints/chat_macros.py`, `api/v1/schemas/chat_macros.py`.
- Modify: `tldw_Server_API/tests/Chat_Macros/unit/test_acp_adapter.py`,
  `test_macro_parser.py`, `test_macro_executor.py`, `test_macro_jobs.py`,
  `test_macro_repository.py` (all in that unit-test directory).
- Modify: shared UI `services/chat-macros.ts`/actual slash caller only if supplied
  presence is otherwise discarded; preserve structured args before defaults.

**Interfaces:**
- `BranchExecutionContext(branch: BranchRef, attempt: int, create_key: str,
  prompt_key: str, source_cut: SourceCut, strategy: Literal["chat_native", "acp_fork"],
  retain_history: bool, retention_source: Literal["explicit", "macro", "user", "temporary"])`.
- Extend async `BranchPromptRunner.run_branch(*, prompt: str,
  snapshot: MacroContextSnapshot, model_selection: dict[str, Any],
  execution_context: BranchExecutionContext | None = None) -> BranchPromptResult`;
  update native runner/fakes.
- `ChatMacroACPBranchRunner(lifecycle: ACPLinkedSessionService)` implements the
  protocol and retrieves captured text by receipt/turn reference.
- `parse_macro_args_with_presence(raw: str | None,
  arg_specs: Mapping[str, MacroArgSpec], *, max_repeated_values: int = 8)
  -> tuple[dict[str, Any], frozenset[str]]` keeps existing `parse_macro_args`
  as the dict-only wrapper; preserve its existing argument signature.
- `resolve_retention_intent(normalized_args: dict[str, Any], supplied_args:
  frozenset[str], macro: MacroDefinition, user_preference: bool) -> tuple[bool, str]`
  lives in macro `settings.py`.

- [x] **Step 1: Add red retention/runner selection tests.**

```python
def test_explicit_false_beats_macro_and_user(wrapup_definition):
    macro = wrapup_definition.model_copy(deep=True)
    macro.execution.retain_scratch_branches = True
    assert resolve_retention_intent(
        {"keep_forks": False}, frozenset({"keep_forks"}), macro, True
    ) == (False, "explicit")
```

Test omitted/default false, declared macro arg OR execution default, user default,
queued edits, `--keep-forks=false` and structured input, YAML/editor round trip.
Fake-backed executor asserts real ACP routing versus native, required failure zero
native calls, eligible `auto` ACP, typed prelaunch fallback and no post-dispatch fallback.

- [x] **Step 2: Run the red macro unit suites.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros/unit -q
```

- [x] **Step 3: Implement frozen input, strategy dispatcher and safe attempts.**

```python
def resolve_retention_intent(normalized_args, supplied_args, macro, user_preference):
    if "keep_forks" in supplied_args:
        return bool(normalized_args["keep_forks"]), "explicit"
    arg = macro.args.get("keep_forks")
    if (arg is not None and arg.default is True) or macro.execution.retain_scratch_branches:
        return True, "macro"
    return (True, "user") if user_preference else (False, "temporary")
```

Persist raw supplied-argument presence, resolved value/source and one verified
source cut at admission. Check source owner/scope/expiry/prefix fingerprint/context
budget inside ACP transaction. Queued appends do not alter cut; changed/purged
history never reconstructs from browser or fetches latest as fallback.

Jobs injects strategy dispatch instead of unconditional LLM runner. Before ACP
create/prompt, persist attempt identity; use `create_child` for capacity, identical
prefix copy and creation, then `prompt` for task dispatch. Finalize in `finally` on success,
failure/cancel/timeout/capture error/restart; stop only owned child, not parent/shared
runner. Separate cleanup status from successful output.

ACP retry uses receipt disposition: known prelaunch failure may retry; unknown
create/dispatch requires reconciliation; known failed execution retries only after
verified stop. No timeout rerun via native. Status writes preserve lifecycle refs;
temporary copies purge after stop; failed/cancelled retained history is actual
captured partial conversation. No attempt browser or combined invented history.

- [x] **Step 4: Green retry/cancel/merge/postback and integrated real proof.**

Verify parent untouched, distinct attempt identities, no duplicate uncertain child,
best-effort/all-failed output and immutable idempotent postback. Rerun Stage 1 actual
proof through integrated service. Update every fake protocol signature.

- [x] **Step 5: Scoped lint/Bandit/caller typecheck and commit.**

Commit: `feat(chat-macros): execute retained ACP branches safely (TASK-13379)`.
Checkpoint Stage 3 after all outcome paths preserve stop/capture guarantees.

Stage 3 completion verification (2026-12-22): Landed on branch
`feat/chat-macros-acp-stage3` stacked on Stage 2 PR #5966 (`46658c2e679`,
commits `98ab55ecd1d`, `346a52d3994`, `625df2bc4bd`, `1e2cf5e2222`,
`b49441948f1`, `2ccc2ee6ca9`). Implemented `ACPLinkedSessionService`
(`create_child`, serialized idempotent `prompt`, verified `stop`,
`get_prompt_receipt`, `reconcile`, `reconcile_session`, `read_linked_history`),
ACP REST/WS linked routing (preserving ordinary unlinked ACP behavior and
enforcing owner checks prior to linked command denial), `ChatMacroACPBranchRunner`,
admission-time `supplied_args` / `resolve_retention_intent` / verified
`SourceCut` freezing across REST and slash-command entry points, actual
`auto` / `acp_fork` strategy dispatch with atomic stale-generation CAS guards
and verified-stop temporary purging. Independent Task 5, Task 6, and whole-branch
Stage 3 Gemini Carbon High reviews + scoped re-reviews all signed off clean
(`0` Critical, `0` Important, `0` Minor). Verified with fresh Python 3.12 runs
(`752 passed` across Chat Macros unit/property/API, ACP linked/sessions/WS, and
executor structure pins; `263 passed` across socket-dependent ACP owner-transport
and live proof suites; `3 passed, 0 skipped` on live PostgreSQL v110->v111 and
SQLite v104->v105 macro parity; `4 passed, 0 skipped` on live PostgreSQL
`test_chacha_jobs_workers_postgres.py`; `117 passed` on `static_lint_suite.py`;
`guard_python_suppressions_and_todos.py`, `ruff` & `mypy` diff-ratchets `0` new
findings, project-venv Bandit without `-ll` `0` new findings, zero raw SQL
outside `DB_Management/` and `Chat_Macros/repository.py`, `git diff --check`
clean). Stage 4 routes/services (`acp_restore.py`, `open-acp`,
`prompt-operations/{key}`, Resource Governor policies) and `config.txt` positive
capacity defaults remain untouched.
ADR check: no new ADR required; governed by [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).
Stage 4 handoff: rebase `feat/chat-macros-acp-stage3` onto `origin/dev` once
PR #5966 merges; Task 7 builds `acp_restore.py` on `ACPLinkedSessionService.create_child(mode="interactive")`
and `ChatMacroRepository.advance_acp_head(..., root_session_id=...)`; Task 8
wraps `ACPLinkedStore.read_linked_messages` across ACP detail/events/artifacts/SSE
and admin/health loaders and enforces generic fork denial.

## Stage 4: Governed Restore And Reads

**Goal:** Fresh on-demand restore converges without auth/expiry gaps.
**Tests:** Scoped Job correlation, lost admission, stale generation after GC,
read/purge/bootstrap expiry, current config/policy and multi-cycle continuation.
**Status:** Complete (Task 7 and Task 8 passed; Stage 5 not started).

### Task 7: Jobs-Backed Restore, Status And Reconciliation

**Files:**
- Create: `core/Chat_Macros/acp_restore.py`.
- Modify: macro jobs/repository/worker dispatch and macro API schemas/routes.
- Modify: `tldw_Server_API/Config_Files/resource_governor_policies.yaml` and
  `services/startup_resource_governor.py`,
  `core/Resource_Governance/authnz_policy_store.py` only where AuthNZ-backed
  route-map loading/coverage requires it; no global Jobs uniqueness change.
- Create: `tldw_Server_API/tests/Chat_Macros/integration/test_acp_restore_api.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/unit/test_acp_restore_jobs.py`.
- Modify: `tldw_Server_API/tests/Resource_Governance/test_auth_route_map_coverage.py`.

**Interfaces:**
- Async `open_acp_branch(user_id: int, run_id: str, branch_id: str,
  expected_generation: int, expected_history_revision: int, key: str) -> OperationReceipt`.
- `restore_job_key(receipt_id: str) -> str`;
  `validate_restore_job(job: dict[str, Any], receipt: OperationReceipt) -> None`.
- Existing `CHAT_MACROS_DOMAIN`/`chat_macro_jobs_queue()` with worker job kinds
  `chat_macro_acp_open`, `chat_macro_acp_reconcile`.
- POST `/api/v1/chat/macros/runs/{run_id}/branches/{branch_id}/open-acp` body:
  bounded `idempotency_key`, `expected_generation`, `expected_history_revision`.
- Existing run detail supplies sanitized receipt/status polling; prompt status GET
  `/api/v1/acp/sessions/{session_id}/prompt-operations/{key}` requires generation
  query and current owner/scope authorization. WS/worker reuse the same service.

- [x] **Step 1: Add red Job correlation/concurrent-open tests.**

```python
def test_job_key_is_receipt_derived_not_raw_client_key():
    assert restore_job_key("receipt-1") != restore_job_key("receipt-2")
```

Test two owners sharing raw key, active/archive lookup and mismatch for every owner/
receipt/branch/generation/domain/queue/type field. Test lost enqueue acknowledgement,
temporarily absent lookup, proven rollback, failed create and ready replay after close.

- [x] **Step 2: Run red restore/API/governance slices.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros/unit/test_acp_restore_jobs.py tldw_Server_API/tests/Chat_Macros/integration/test_acp_restore_api.py tldw_Server_API/tests/Resource_Governance/test_auth_route_map_coverage.py -q
```

- [x] **Step 3: Implement receipt-bound enqueue, current auth and copy/publish.**

```python
def restore_job_key(receipt_id: str) -> str:
    return f"chat-macro-acp:receipt:{receipt_id}"
```

Server receipt IDs are globally unique. Persist Job key/expected correlation before
enqueue; validate returned/looked-up Job before using/polling/cancelling it. Existing
`get_job_or_archived_by_idempotency_key` receives exact owner/domain/queue/type/key.
Unknown admission keeps claims/reservations; only proven non-admission retries same
identity. Mismatch means typed recovery, not fresh duplicate. Reconciliation Jobs
are bounded and durable, not one new timer per branch.

Claim-first auth/token scope/current persona/workspace/config/RG policy and budget
reservation precede create. Missing required policy denies. Restore only terminal
macro branches with verified retained latest history; unsupported rich content or
context overflow fails explicitly. Copy history/minimal lineage with original
anchor through `create_child(mode="interactive")`, deriving its `SourceCut` from
verified latest history. Do not duplicate copy/admission logic in the Job handler.
Recheck expiry before publishing ID, and stop a newly expired
runtime. Open is not a turn; first prompt consumes bootstrap.

Publish current head via generation/revision/receipt CAS. Different keys during
one authorized active generation converge; stale preconditions cannot create.
Replay closed/failed receipt is conflict requiring fresh detail and intentional
new key, never stale ID. Response mapping: 200 ready, 202 pending, 404 absent/not-owned,
403 current scope revoked, 409 typed lifecycle/input conflict, 429/503 admission.
Status polling never dispatches. Rebuild current policy, not saved credentials/grants.

- [x] **Step 4: Green crash/GC/repeated continuation tests.**

Crash after claim/enqueue/create/copy/head projection; reconcile one identity.
Test stale generation after receipt GC and failed creates consuming generation.
Continue/close/reopen multiple cycles preserves latest turns/root lineage, immutable
output, and cleanup after owner/run deletion without history read or replacement.

- [x] **Step 5: Security/contract checks and commit.**

Commit: `feat(chat-macros): add governed Jobs-backed ACP restore (TASK-13379)`.
Regenerate schemas using Task 9 commands with each public API change, not stale.

### Task 8: Guard Linked Content Reads And Deny Generic Forks

**Files:**
- Modify: linked store/service, ACP DB/store service and ACP detail/events/artifacts/
  stream/fork route boundaries in `api/v1/endpoints/agent_client_protocol.py`.
- Modify: content-bearing admin/health loaders; identify exact callers with
  `rg -n 'get_session|list_sessions_with_messages_since|raw_data'` before edits.
  Current boundaries include `services/admin_acp_sessions_service.py`,
  `api/v1/endpoints/admin/admin_acp_agents.py` and
  `core/Agent_Client_Protocol/execution_health.py`; guard before the latter
  receives content rather than replacing its summary logic.
- Create: `tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_history_access.py`.
- Modify: existing ACP endpoint/fork-lineage/health/store tests.

**Interfaces:**
- Store `read_authorized_history(user_id: int, session_id: str, now: datetime,
  retention_seconds: int) -> list[dict[str, str]]` checks owner/linkage/expiry
  transactionally. Current scope checks wrap it; unlinked path keeps live checks.
- Async service `assert_linked_content_access(user_id: int, session_id: str) -> None`.
- Sync service `assert_generic_fork_supported(session_id: str) -> None` and
  store `has_macro_origin(session_id: str) -> bool`.

- [x] **Step 1: Add red expired-bootstrap/metadata-anchor/fork tests.**

```python
def test_linked_generic_fork_denies_before_allocation(
    linked_service, active_linked_session, fake_runtime
):
    before = len(fake_runtime.created_session_ids)
    with pytest.raises(LinkedACPError, match="linked_session_fork_unsupported"):
        linked_service.assert_generic_fork_supported(active_linked_session.session_id)
    assert len(fake_runtime.created_session_ids) == before
```

API tests independently count actual create calls. Inject clock expiry after Open
before first prompt; detail/events/artifacts/SSE replay/live updates/admin-health
loaders expose no expired raw content even pre-purge. Policy/budget/close/metadata
touches do not advance anchor; genuinely captured turns do.

- [x] **Step 2: Run red read/fork/health suites.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Agent_Client_Protocol/test_acp_linked_history_access.py tldw_Server_API/tests/Agent_Client_Protocol/test_acp_fork_lineage.py tldw_Server_API/tests/Agent_Client_Protocol/test_acp_health_routes.py -q
```

- [x] **Step 3: Implement shared read-time guard and pre-allocation fork denial.**

```python
def assert_generic_fork_supported(self, session_id):
    if self.store.has_macro_origin(session_id):
        raise LinkedACPError("linked_session_fork_unsupported")
```

Persist independent conversation activity; generic `last_activity_at` mutations
cannot extend linked retention. Copy inherits anchor, captured actual turns advance
it atomically. Current retention policy, including negative disabled age purge,
governs reads; read/copy/purge serializes. Live streams recheck before content delivery,
not only handshake. Stop with typed expiry, no stale raw replay. Admin loader
content does not bypass configured linked privacy; sanitized metadata may remain.

Keep existing live ownership checks. Separate stopped-history restore authorization
does not replace them globally. Reject linked generic forks before copy/create;
unlinked forks unchanged. Purged ancestors cannot cause unrelated fallback. No
checkpoint/filesystem restore or descendant registry.

- [x] **Step 4: Green read/purge races and ordinary ACP compatibility.**

Run unlinked prompt/fork/WS/bootstrap/history tests alongside linked tests. Mixed
admin/health batches must exclude expired linked payload without losing ordinary
authorized records or sanctioned sanitized lifecycle metadata.

- [x] **Step 5: Scoped lint/Bandit and commit.**

Commit: `fix(acp): enforce linked history expiry across reads (TASK-13379)`.
Checkpoint Stage 4 only after new ingress policy coverage and all content guards pass.

Stage 4 completion verification (2026-12-22): Landed on branch
`feat/chat-macros-acp-stage4` stacked on Stage 3 draft PR #5972 (`718a9271295`,
commits `a9366bc98c7`, `d35cbfd4c58`, `11c02429f74`, `b0568567244`,
`77e4869e0d3`, `9a3a5a3106d`). Task 7 implemented `core/Chat_Macros/acp_restore.py`
(`restore_job_key`, strict `validate_restore_job`, `open_acp_branch`,
`handle_chat_macro_acp_open_job`, bounded durable `handle_chat_macro_acp_reconcile_job`
with `ACP_Sessions_DB` v21->v22 `reconcile_attempts`/`reconcile_error_code`,
sanitized `project_branch_lifecycle`), `ChatMacroRepository.get_branch` /
`sync_acp_branch_projection` / `advance_acp_head` enhancements, `jobs.py`
3-type dispatch & `should_cancel_chat_macro_job` branching, `POST /api/v1/chat/macros/runs/{run_id}/branches/{branch_id}/open-acp`
with `TokenScopeGuard` + fail-closed `chat_macros.open_acp` Resource Governor
policy & `privilege_catalog.yaml` registration, `GET /api/v1/acp/sessions/{session_id}/prompt-operations/{key}?generation=N`,
and regenerated `apps/packages/api-types/openapi.fingerprint.json` & `paths.d.ts`.
Task 8 implemented serialized `ACPLinkedStore.read_authorized_history` &
`has_macro_origin` / `resolve_macro_origin_branch`, eliminated all `last_activity_at`
linked-expiry fallbacks and metadata-touch retention extensions, added
`ACPLinkedSessionService.assert_linked_content_access` & `assert_generic_fork_supported`,
enforced pre-purge expiry & scope guards across ACP REST detail/events/artifacts/diagnostics/updates/plan,
SSE (`SSEConsumer.before_emit`), WS (`/stream` + `/acp/multiplex` per-frame `before_emit`),
admin/health loaders, and `agent_orchestration._enrich_task_runs`, and enforced
pre-allocation `409 linked_session_fork_unsupported` generic fork denial while
preserving ordinary unlinked ACP routes 100%. Independent Task 7, Task 8, and
whole-branch Stage 4 Gemini Carbon High reviews + scoped re-reviews all signed
off clean (`0` Critical, `0` Important, `0` Minor). Verified with fresh Python
3.12 runs (`875 passed` across Chat Macros unit/property/API/restore/proof, ACP
linked/fork/health/persisted/DB/WS/storage, RG route-map/policy consistency,
Privilege Catalog, OpenAPI contract artifacts, and executor structure pins;
`281 passed` across Multiplex & `Agent_Orchestration`; `263 passed` across
unsandboxed socket ACP proof suites; `3 passed, 0 skipped` on live PostgreSQL
v110->v111 & SQLite v104->v105 macro parity; `117 passed` on `static_lint_suite.py`;
`rg_route_map_lint.py`, `guard_python_suppressions_and_todos.py`, `ruff` (53 files)
& `mypy` (31 files) `0` new findings, project-venv Bandit without `-ll` `0` new
findings, zero raw SQL outside `DB_Management/` & `Chat_Macros/repository.py`,
`git diff --check` clean).
ADR check: no new ADR required; governed by [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).
Stage 5 handoff: build UI continuation & lifecycle controls in `apps/packages/ui/`
against `POST /api/v1/chat/macros/runs/{run_id}/branches/{branch_id}/open-acp`,
`GET /api/v1/chat/macros/runs/{run_id}` sanitized branch lifecycle fields, and
`GET /api/v1/acp/sessions/{session_id}/prompt-operations/{key}?generation=N`;
note OpenAPI contract artifacts live at `apps/packages/api-types/openapi.fingerprint.json`
and `apps/packages/api-types/paths.d.ts` (replacing the retired `apps/tldw-frontend/lib/api/openapi.fingerprint.json` path).

## Stage 5: UI And Release Verification

**Goal:** Ergonomic server-backed continuation and verified complete lifecycle.
**Tests:** Vitest interactions, fresh schema/typecheck, fault/property suites,
actual profile proof and Playwright desktop/mobile screenshots/interactions.
**Status:** Complete (Task 9 and Task 10 passed; zero production `MacroRuntimeProfile`s enabled pending Linux re-certification and PR stack merge).

### Task 9: Server Navigation, Retry Keys And Lifecycle Controls

**Files:**
- Modify: `apps/packages/ui/src/services/chat-macros.ts` and its tests.
- Modify: `apps/packages/ui/src/components/Option/ChatWorkspace/MacroRunDetailDrawer.tsx`
  and its existing test.
- Modify: shared `hooks/useACPSession.tsx`, `store/acp-sessions.ts` and their tests.
- Modify: ACPPlayground `index.tsx`, `ACPSessionPanel.tsx`, `ACPChatPanel.tsx`/tests.
- Modify: settings/editor controls only where retention round-trip requires it.
- Regenerate: `apps/tldw-frontend/lib/api/generated/schema.d.ts` (ignored build
  artifact) and tracked `apps/tldw-frontend/lib/api/openapi.fingerprint.json`.

**Interfaces:**
- `openChatMacroACPBranch(runId: string, branchId: string, request: {
  idempotency_key: string; expected_generation: number;
  expected_history_revision: number })` returns the normal typed API result.
- Server detail adds macro origin/generation/history/actions; hydrate server ID
  using existing detail loading and `setActiveSession`, never local-only fork.
- Linked prompt hook retains one key per logical send through reconnect/lost ack,
  polls existing receipt and generates a new key only for intentional new turn.
- `getLinkedForkDisabledReason(metadata): string | null` returns the linked typed
  denial or null for normal sessions, without replacing server enforcement.

- [x] **Step 1: Add red drawer/service/hook/store tests.**

```tsx
it("does not offer retained actions for native branches", async () => {
  vi.mocked(getChatMacroRun).mockResolvedValue({
    ok: true, status: 200, data: nativeRunDetail
  })
  render(<MacroRunDetailDrawer runId="run-1" open onClose={vi.fn()} />)
  await screen.findByText("Branches")
  expect(screen.queryByRole("button", { name: "Open in ACP" })).toBeNull()
})
```

Use existing imports/mocks; define `nativeRunDetail` as native branch requesting
retention but with no child and `history_status: "none"`. Test saved/active/expired/
cleanup/recovery states, pending/ready polling, same-key retry, no local fork,
account/workspace change during pending navigation, expired cache and fork denial.

- [x] **Step 2: Run red Vitest slice from `apps/packages/ui`.**

```bash
bun run test src/services/__tests__/chat-macros.test.ts src/components/Option/ChatWorkspace/__tests__/MacroRunDetailDrawer.test.tsx src/hooks/__tests__/useACPSession.test.tsx src/store/__tests__/acp-sessions.test.ts
```

- [x] **Step 3: Implement lifecycle state, stable keys and existing navigation.**

```ts
const request = {
  idempotency_key: crypto.randomUUID(),
  expected_generation: branch.runtime_generation,
  expected_history_revision: branch.history_revision
}
```

Construct once for intentional Open and reuse on uncertain retry. Definitive
stale/closed/failed conflict refreshes detail and requires explicit new action,
not auto new-key dispatch. Separate Saved/Active/Expired/Cleanup Pending/Recovery
Required and cleanup indicators; no native/no-child action, no premature Open.
Poll without create, hydrate returned server ID, invalidate pending account/workspace
navigation, discard expired in-app transcript/bootstrap caches. Disable linked
generic fork with typed reason. Close stops agent; next Open uses latest history.
Restore action communicates history/lineage only. Use current dense design system,
icons/spacing/focus behavior; no new landing page or decorative layout.

- [x] **Step 4: Regenerate and verify with CI-matched dependencies.**

```bash
source .venv/bin/activate
python -m pip show pydantic
make openapi-fingerprint
make openapi-drift-check
```

Use current CI/project versions (planning pyproject requires
`pydantic>=2.13.5,<2.14.0`), not an old temporary overlay. With venv still active,
in `apps/tldw-frontend` run `bun run generate:api-types` and `bun run typecheck`.
Only tracked fingerprint is committed; ignored generated schema is rebuilt for
typecheck. Review generated contract diff. Rerun UI slice plus ACP/settings tests.

- [x] **Step 5: Browser QA and commit.**

During execution start frontend dev server on a free port and provide URL. Real
Playwright interactions/screenshots at 1440x900 and 390x844 cover focus/keyboard,
scroll, no overlap, disabled actions, polling/races and visible recovery. Evidence
contains no private transcript/credentials. Commit:
`feat(chat-macros): open retained history in ACP (TASK-13379)`.

### Task 10: Fault/Property Coverage And Release Gate

**Files:**
- Modify: `tldw_Server_API/tests/Chat_Macros/property/test_acp_lifecycle_properties.py`.
- Create: `tldw_Server_API/tests/Chat_Macros/integration/test_acp_retention_lifecycle.py`.
- Modify: linked fixtures, actual runtime proof tests/evidence and relevant ACP/
  macro README operator/API documentation, task/spec/plan progress.

**Interfaces:**
- Uses real repo/ACP stores, public routes, injected clock/owner; no new abstraction.
- Stateful invariants: one dispatch/key, one runtime/active generation, uncertain
  teardown occupies capacity, no expired raw reads/stale head update, immutable
  original output across continued-history cycles.
- Final evidence binds exact measured profile/config fingerprint to final SHA,
  commands/results/limitations/security reports, not earlier speculative claims.

- [x] **Step 1: Add failing crash-window and multi-cycle tests.**

```python
@pytest.mark.asyncio
async def test_unknown_stop_keeps_capacity(
    linked_service, active_linked_session, linked_store, fake_runtime
):
    fake_runtime.fail_close = True
    await linked_service.stop(
        user_id=7, session_id=active_linked_session.session_id,
        generation=active_linked_session.generation,
        operation_id="stop-1", reason="user_close",
    )
    assert linked_store.capacity_usage(7)["runtime_slots"] == 1
```

Stop returns non-confirming evidence and durable recovery, never drops handles.
Faults after claim/enqueue/create/copy/barrier/capture/head-CAS/stop must recover
without duplicate dispatch. Hypothesis RuleBasedStateMachine sequences open/prompt/
cancel/close/expire/revoke/restart/reconcile/GC against real DAO transitions and a
reference model. Fixed sleeps and happy-path call counts alone are insufficient.

- [x] **Step 2: Run red integration/property tests and fix only evidenced gaps.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros/integration/test_acp_retention_lifecycle.py tldw_Server_API/tests/Chat_Macros/property/test_acp_lifecycle_properties.py -q
```

Each fix needs deterministic regression and scoped review. Design change/broader
infrastructure requires requester review, never relaxed invariant or disabled test.

- [x] **Step 3: Verify complete touched domains and actual profile again.**

```bash
source .venv/bin/activate
python -m pytest tldw_Server_API/tests/Chat_Macros tldw_Server_API/tests/Agent_Client_Protocol tldw_Server_API/tests/Services/test_chat_macros_jobs_worker_startup.py tldw_Server_API/tests/Resource_Governance/test_auth_route_map_coverage.py -q
python -m pytest tldw_Server_API/tests/Services/test_openapi_contracts.py -q
make openapi-drift-check
```

Run impacted admin/Jobs/AuthNZ suites and ChaChaNotes PostgreSQL parity through
standard repo fixtures. Skip Postgres only on their explicit unavailable result;
record limitation. Rerun Task 2 actual proof against final code for every enabled
profile, separate Jobs/API processes. Version/config changes invalidate old proof.

- [x] **Step 4: Final scoped format/security/UI evidence.**

```bash
source .venv/bin/activate
python -m ruff check tldw_Server_API/app/core/Chat_Macros tldw_Server_API/app/core/Agent_Client_Protocol tldw_Server_API/app/core/DB_Management/acp_linked_store.py tldw_Server_API/app/services/acp_linked_session_service.py
python -m bandit -r tldw_Server_API/app/core/Chat_Macros tldw_Server_API/app/core/Agent_Client_Protocol -f json -o /tmp/bandit_TASK_13379_core.json
python -m bandit tldw_Server_API/app/core/DB_Management/acp_linked_store.py tldw_Server_API/app/core/DB_Management/ACP_Sessions_DB.py tldw_Server_API/app/core/DB_Management/ChaChaNotes_DB.py tldw_Server_API/app/services/acp_linked_session_service.py tldw_Server_API/app/services/admin_acp_sessions_service.py tldw_Server_API/app/api/v1/endpoints/agent_client_protocol.py tldw_Server_API/app/api/v1/endpoints/chat_macros.py tldw_Server_API/app/api/v1/endpoints/admin/admin_acp_agents.py -f json -o /tmp/bandit_TASK_13379_boundaries.json
git diff --check
```

Include any touched helper/Sandbox/auth files in scoped lint/security. Compare
pre-existing findings with baseline, fix new changed-code findings without broad
exclusions. Format touched Python/TS/Go without unrelated churn; repeat Vitest/
typecheck/browser matrix. Record actual outcomes, not commands alone or forecasts.

- [x] **Step 5: Review, commit and honor PR/merge/finalization gates.**

Self-review/request code review; fix findings with tests, then commit:
`test(chat-macros): verify ACP retention lifecycle and recovery (TASK-13379)`.
Obtain human implementation Change Summary before merge. Push/create/attach the
implementation PR only through the requested workflow, not implicitly from plan
approval. Never bypass required checks/review/merge policy. Finalize TASK-13379
only with acceptance criteria/Definition of Done met. Remove only this task's plan
after all stages are done if repo policy requires it; preserve accepted spec/ADR.

Stage 5 completion verification (2026-12-22): Landed on branch
`feat/chat-macros-acp-stage5` stacked on Stage 4 draft PR #5974 (`5b8f2ba13f8`,
commits `0422345ed2c`, `d88b4cf019d`, `869149e908e`, `7976c108807`). Task 9
exposed strictly sanitized nullable macro-linkage metadata on `ACPSessionInfo`/
`ACPSessionDetailResponse` and `SessionRecord`, regenerated `apps/packages/api-types/openapi.fingerprint.json`
& `paths.d.ts` (and gitignored `schema.d.ts` with Python 3.12 / `pydantic 2.13.5`),
implemented server-backed `openChatMacroACPBranch` & `getACPPromptOperation`,
structured FastAPI `detail.code` parsing in `ACPRestClient`, owner-switch-safe
`MacroRunDetailDrawer` 202 polling / `409` refresh / disabled states, stable-key
linked prompt handling & WS `receipt_state` recovery in `useACPSession`,
monotonic expiry & tombstones in `acp-sessions.ts`, `getLinkedForkDisabledReason`
in `ACPSessionPanel`, and guided round-trip + user default `retain_scratch_branches`
in `ChatMacrosSettings` / `chat-macro-editor-utils.ts`. Task 10 added
`ACPLinkedLifecycleStateMachine` (Hypothesis `RuleBasedStateMachine`, 25 examples
x 18 steps over real SQLite stores, which caught and fixed a purged-session
projection bug in `acp_restore.py`), 10 deterministic crash-window & multi-cycle
E2E integration tests in `test_acp_retention_lifecycle.py`, and operator/proof
documentation updates in `Chat_Macros/README.md`, `Agent_Client_Protocol/README.md`,
and `Docs/Development/CHAT_MACROS_ACP_RUNTIME_PROOF_TASK_13379.md`. Independent
Task 9 and whole-branch Stage 5 Gemini Carbon High reviews + scoped re-reviews
signed off clean (`0` Critical, `0` Important, `0` Minor). Fresh verification on
`7976c108807`: Frontend Vitest `12/12` files (`148 passed`), `check-shared-hooks.mjs`
(`6,998` files, `0` failures), `tsc --project tsconfig.strict.json` /
`check-strict-ts-ratchet.mjs` / `tsc --noEmit` exit `0`, Playwright real browser
QA at `1440x900` & `390x844` clean; Backend `778 passed` (18-target Chat Macros,
ACP linked/sessions/WS, worker startup, OpenAPI contracts/artifacts, RG route-map
& policy consistency) + `29 passed` (ACP fork lineage, health routes, stdio adapter)
+ `263 passed` (unsandboxed socket ACP owner-transport `57/57` solo & live proof
suites) + `3 passed, 0 skipped` (live PostgreSQL v110->v111 & SQLite v104->v105
macro parity) + `117 passed` (`static_lint_suite.py`), `rg_route_map_lint.py`
(`policies=45`), `guard_python_suppressions_and_todos.py`, `ruff` (`54` files, `0`
new), `mypy` (`31` files, `0` new), project-venv Bandit without `-ll` (`0` findings
in changed prod/test lines; pre-existing baselines unchanged in
`/tmp/bandit_TASK_13379_core.json` and `/tmp/bandit_TASK_13379_boundaries.json`),
`git diff --check` clean. Fail-closed boundary preserved: zero production
`MacroRuntimeProfile`s enabled in `tldw_Server_API/app/`, `get_acp_linked_session_service()`
returns `None`, and `config.txt` ships no positive default linked capacity caps.
Host limitation: the pinned Linux arm64 Landlock live proof cannot re-execute on
macOS Darwin; production profile enablement requires re-running the live proof
harness on the target Linux image/version/config.
ADR check: no new ADR required; governed by [ADR-136](../../ADR/136-chat-macros-acp-history-only-restore.md).

## Spec Coverage And Handoff

| Approved requirement | Tasks |
| --- | --- |
| Real profile, owner/epoch, cross-process and restriction proof | 1-2; integrated reruns 6/10 |
| Current interactive policy versus background restriction | 2/5/7/10 |
| Strategy, required failure, source cut and prelaunch fallback | 6 |
| Retention presence/defaults/frozen intent/history-only continuation | 6-7/9 |
| Independent states, receipts, original/root/latest and migrations | 3/5-8 |
| Finite owner/global capacity, bounded capture, safe GC | 3-5/8/10 |
| Caller keys, completed retry, bootstrap/fence/barrier | 2-3/5/9-10 |
| Stop on all outcomes/maintenance/revoke/delete | 2-6/8/10 |
| Unique Job key/correlation/unknown admission | 7/10 |
| Current auth/token scope/config/RG | 2/5/7-8 |
| Expiry at copy/publish/read/stream; anchor/cache invalidation | 3/5/7-9 |
| Linked generic fork denial, ordinary compatibility, no checkpoint claim | 8-10 |
| Sanitized state, server-ID polling/navigation, repeated continuation | 7/9-10 |
| Property/fault/security/contract/browser tests and human PR gate | 3-10 |

After each task, record files, red/green/security results, risks and commit in
TASK-13379. Review at every stage checkpoint; stop on failed feasibility or new
scope rather than advancing. No application code/runtime/provider call/proof was
performed while writing this plan; only design approval is complete.

Choose execution before application edits:

1. **Subagent-Driven:** Fresh implementer per task with spec/code review gates;
   use subagent-driven-development after explicit requester authorization.
2. **Inline Execution:** Execute in this session with executing-plans, preserving
   all task tests and stage review/stop checkpoints.
