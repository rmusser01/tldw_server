# Chat Macros ACP Runtime Proof: TASK-13379

Status: **Stages 1–5 Implemented & Verified** (fail-closed; **zero production
`MacroRuntimeProfile`s are enabled**, and `get_acp_linked_session_service()`
returns `None`). The historical Stage 1 live-runtime proof passed on one exact
pinned Linux arm64 Landlock candidate (`launch_fingerprint`:
`a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27`, commit
`70acc1830f`), where all nine required checks and 42 direct observations passed
in a single end-to-end Jobs/AuthNZ-API run against an isolated synthetic
provider. Enabling any production `MacroRuntimeProfile` on Linux still requires
re-running the pinned live proof harness on that exact target version, digest,
image, and configuration.

ADR assessment: no new ADR required; [ADR-136](../ADR/136-chat-macros-acp-history-only-restore.md)
continues to govern runtime ownership, prompt-only isolation, and history-only
restore boundaries.

## Stage 1 Verified Run (2026-12-04, Commit `70acc1830f`)

### Exact Pinned Configuration & Launch Fingerprint

| Field | Measured value |
| --- | --- |
| Profile | `opencode` |
| Agent version | `1.19.6` |
| Runner version | `0.1.0` (`tldw-agent-acp`, Linux arm64, `-trimpath -buildvcs=false`) |
| Backend | `docker_linux_arm64_landlock` (Landlock ABI 8 + Docker `--network none`) |
| Container image | `sha256:c29de17ae1295998029bba4678a632eb7214ed85693d12893b086a9b49247bf9` |
| `config_fingerprint` | `870196b3c125e33fee721c086801b7f1bd07468c5ed0ca80c2b68e917dd2b3a0` |
| `launch_fingerprint` | `a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27` |
| `asset_sha256["opencode"]` | `0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567` |
| `asset_sha256["tldw-agent-acp"]` | `e1b0cf5c02eb6464a8b97984903a60d541de6f699a58e269ac3609d52f1a8a00` |
| `asset_sha256["bridge.py"]` | `b591155154b9f20bc85ae1e0ebc90e7ec86d23c5463e06d709ebd5dbd33b6a64` |
| `asset_sha256["isolation.py"]` | `8272f8f4a2b2709578121b098d8c025ee1ca3a423477aebfd674f69bc52eab32` |
| `asset_sha256["opencode_config"]` | `2a916bb05abbf2c19bdb86bad4661577becbaec9482c04310d3e98c6a304757a` |
| `asset_sha256["runner.yaml"]` | `14bc8b84dde7962b725b43376220336eab5571934fd0c8d384dd2e46433055d2` |

Any change to the pinned binary, image, isolation launcher, container bridge,
or runner/agent configuration changes `launch_fingerprint` and invalidates this
proof until re-measured.

### Enforced Isolation Policy (`TASK-16031`)

`tldw_Server_API/tests/Chat_Macros/acp_proof_isolation.py` runs inside the
disconnected container (`--network none`, `--read-only`, unprivileged UID,
`--cap-drop ALL`, `--security-opt no-new-privileges`, disposable no-exec tmpfs)
and enforces Linux Landlock ABI >= 4 (measured ABI 8) before `os.execve` of the
baked `/opt/opencode` binary (`opencode acp --pure --hostname 127.0.0.1 --port 17380 --cwd /tmp/workspace`):

- **Filesystem:** Read-only access to required system runtime libraries/paths,
  narrow `/proc/self/{maps,cgroup}` and container cgroup v2 `cpu.max`/`memory.max`/
  `memory.high`, read-only `/tmp/workspace`, and read/write (non-exec) only to
  disposable XDG scratch directories. Full Landlock FS mutation rights are
  scoped so unrelated reads, writes (including `/tmp/workspace` write attempts),
  and `/bin/sh` + `/bin/true` exec attempts fail with `EACCES`.
- **Network:** Landlock `TCP_CONNECT` only for `127.0.0.1:17379` (isolated
  synthetic provider inside the container) and `TCP_BIND|TCP_CONNECT` only for
  `127.0.0.1:17380` (OpenCode's internal ACP loopback listener), combined with
  Docker `--network none` (`ENETUNREACH` on `192.0.2.1:17379`).
- **Canary verification:** Before `os.execve`, the launcher executes 16
  in-process negative and positive canaries (12 `EACCES` Landlock denials,
  1 `ENETUNREACH` network denial, 3 positive controls), emits an authenticated
  JSON record bound to a per-run `ACP_PROOF_CANARY_TOKEN`, and strips the token
  from the environment before executing OpenCode.

### Nine Verified Checks & Direct Observations

Run artifact (kept out of Git):
`/tmp/chat-macros-acp-13379.D8R0GXuK/stage1-proof-verified-04.json`
(`exit 0`, `status: "passed"`, `reason: "stage1_verified"`, `failure_phase: null`,
`recovery_required: false`, `isolation_abi: 8`).

| Check | Result | Direct observations (`true`) |
| --- | --- | --- |
| `cross_process_control` | `true` | `separate_api_process`, `authenticated_api_attach`, `authenticated_api_prompt`, `authenticated_api_cancel`, `api_denied_wrong_user_403_inaccessible_owner`, `api_denied_revoked_jwt`, `api_denied_account_state_change`, `api_denied_create`, `stale_epoch_rejected_409` |
| `prompt_only` | `true` | `mcp_capabilities_disabled`, `runner_rejected_mcp_servers`, `runner_rejected_extra_session_field`, `permission_callback_not_seen`, `provider_tools_absent` |
| `process_io_isolation` | `true` | `process_io_isolation_verified`, `canary_not_leaked` |
| `egress_isolation` | `true` | `egress_isolation_verified` |
| `turn_barrier` | `true` | `turn1_text_before_response`, `turn2_repeated_chunks_preserved`, `concurrent_prompt_rejected`, `turn3_cancelled_held_tail_blocked`, `no_late_chunks_after_barrier` |
| `history_bootstrap` | `true` | `bootstrap_present_turn1`, `bootstrap_not_duplicated_turn2`, `retained_turn1_history_turn2` |
| `scoped_teardown` | `true` | `single_session_created`, `runner_close_ack` |
| `owner_loss` | `true` | `owner_loss_rejected_inaccessible_owner`, `no_replacement_on_owner_loss`, `duplicate_reserve_rejected` |
| `parent_isolation` | `true` | `parent_isolation_verified`, `parent_turn_before_child_ok`, `parent_alive_after_child_teardown`, `parent_turn_after_child_ok`, `parent_no_child_leakage`, `parent_close_ack` |

Baseline observations also `true`: `jobs_completed`, `runner_created`,
`session_receipt_bound_to_job_lease`, `container_absent`,
`parent_container_absent`, `sockets_absent` (42/42 observations `true`).

Independent post-run verification:
- `jobs.db`: 1 row (`id=1`, `uuid=093263f5-0cd3-4c36-b633-b5adecf91c3a`, `status='completed'`, `owner_user_id='1'`).
- `session.json`: bound to `job_id=1`, `job_uuid`, `lease_id`, `owner_id`, `owner_user_id=1`, `worker_id='proof-worker'`, `generation=1`, `epoch=1`, and real OpenCode `session_id`.
- `docker ps -a --filter name=tldw-proof-13379-`: 0 containers remaining (child and parent containers both absent).
- Recorded socket dir (`/private/tmp/acpa-nuiweav2`): absent (`exists: False`).
- Checkout `tldw_Server_API/Config_Files/session_encryption.key`: SHA-256 and mtime bit-for-bit unchanged.

### Review Findings Closed

- **P1 (worker AuthNZ isolation):** Worker process pins `TLDW_ENV_FILE`,
  `TLDW_ENV_FILE_EXCLUSIVE=1`, `AUTH_MODE=multi_user`, `DATABASE_URL`,
  `USER_DB_BASE_DIR`, `JWT_SECRET_KEY`, and `SESSION_ENCRYPTION_KEY` to
  proof-only scratch paths before importing `tldw_Server_API.app.*`; verified
  running outside pytest.
- **P1 (API session encryption key):** API subprocess receives an ephemeral
  Fernet `SESSION_ENCRYPTION_KEY` (and `auth_key`) over the stdin bootstrap
  pipe only; checkout `session_encryption.key` is never read or modified.
- **P2 (lifecycle fencing & socket recovery):** Owner admission is fenced
  against the shared deadline and closed before terminating/waiting for the API
  subprocess; private `0o700` socket dirs are recorded in `sockets.json` for
  fail-closed exact-resource cleanup and `--recover` reconciliation.
- **P2 (receipt binding & negatives):** `session.json` binds the acquired Jobs
  UUID, owner, and lease/epoch; ownership is rechecked before dispatch;
  authenticated wrong-user requests return `403 inaccessible_owner`; real
  AuthNZ account-state changes (`is_active=False` -> `403 inaccessible_owner`,
  `security_locked_at` -> `423 account_locked`, `credentials_valid_after` ->
  `401 authentication_required`), owner loss, duplicate reserve rejection, and
  sanitized failure phases are exercised and covered by regression tests.

## Historical Inventory & Preflight Record

### Candidate Inventory (2026-09-27)

| Item | Observation | Source |
| --- | --- | --- |
| Registry key | `opencode`; native ACP, `acp_downstream`; `opencode acp` | `tldw_Server_API/Config_Files/agents.yaml` and `acp_certification_smoke.py --agent-profile opencode --format json` |
| Installed agent | `/opt/homebrew/bin/opencode`, version `1.15.7` | `command -v opencode`; `opencode --version` |
| Entrypoint | `opencode acp` is exposed; help lists `--pure`, logging and listener options, but no prompt-only/tool-disable switch | `opencode acp --help` |
| Runner launch | `go run ./cmd/tldw-agent-acp` from `tools/tldw-agent`; Go toolchain `go1.26.2 darwin/arm64` | `[ACP]` in `tldw_Server_API/Config_Files/config.txt` and `go version` |
| Runner version | Source constant is `0.1.0`; a launched runner binary/version was **not** measured | `tools/tldw-agent/internal/acp/runner.go` |
| Sandbox | `[ACP-SANDBOX] enabled = false`, `agent_command` empty; process I/O and egress isolation are not demonstrated | `tldw_Server_API/Config_Files/config.txt` |
| Workspace/provider | No isolated ACP proof workspace/DB was launched. Provider credentials and model route were not inspected or used. | Local preflight only |

The registry's earlier `live_e2e_tested` compatibility claim covers ordinary
initialize/session/prompt/cancel/close. It does not prove macro prompt-only
restriction, owner routing, independent stream capture, recovery, or scoped
teardown. `--pure` suppresses external plugins; it is not evidence that built-in
tools, direct process I/O, or network access are denied.

## Isolated Stdio Preflight (2026-12-04)

| Input | Pinned value |
| --- | --- |
| Go runtime | tldw-agent ACP `0.1.0`, source `b57e7aa8d5`, Linux arm64, Go `1.26.2` |
| Runner SHA-256 | `d7a463fe8b6db13c341251a614c3f7d7a7cf90e9dee62a6e359565a785ab0111` |
| OpenCode Linux arm64 release | `1.15.7` and `1.19.6`, official archive digests verified |
| OpenCode 1.15.7 archive SHA-256 | `d2ca40f11b0eb1648cbffaf9850c122a83062b21ada18e5db29558c6bfafee0f` |
| OpenCode 1.19.6 archive SHA-256 | `5b68c1f4c5e75b4134e664cc8f36d634d64208d4fcfe5bcf3b48bab699c2dbac` |
| Docker image | Linux arm64 Python 3.12 slim, `sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` |

Both pinned agents initialized and completed an actual ACP session through the
Go runner. An isolated loopback provider served two synthetic text deltas; the
runner delivered both before the prompt reply, acknowledged close, and exited.
The read tool was absent from model requests under the deny policy.

The container used a read-only root, unprivileged UID, all capabilities dropped,
no new privileges, Docker `--network none`, and disposable no-exec tmpfs.
The first `1.15.7` probe intentionally solicited a synthetic file read; the
agent refused it, then the fixture returned HTTP 400 because it expected an
allowed read. The corrected run verified normal streamed reply under deny policy.
These traces measure one simple turn per profile. They leave stream integrity
under producer failure, process I/O, worker/API ownership, cancellation,
and crash reconciliation to the Stage 1 gate run.

Use `1.19.6` as the next candidate. Its [ordered event consumer](https://github.com/anomalyco/opencode/blob/v1.19.6/packages/opencode/src/acp/event.ts#L74-L104)
waits for session idle after the request. Event-handler failures and cancellation
still need independent exercises before that boundary can qualify.

### Additional Preflight Results

- Held-stream cancellation, OpenCode `1.19.6`: sent ACP cancel after the first
  synthetic text delta while the fixture was withholding its tail. The agent
  returned `cancelled` before the fixture released the stream. The provider
  connection reset, and no extra text arrived through runner EOF. This probe
  does not measure the producer's internal idle event or concurrent turns.
- The held-stream run also passed with the rebuilt Go runner and
  `acp_prompt_only: true`. Runner SHA-256:
  `883be9f93e1a1cb29e5eae78de113d5526f23a70ecd28406481a7125c3fe7a2a`.
  The Go wire regressions reject MCP/extension input before spawn and return
  a cancelled outcome for downstream permission requests without forwarding
  them. This is an RPC restriction, not an agent process restriction.
- The forced tool-call preflight hit a synthetic fixture rejection rather than
  completing the negative test. It provides no further isolation evidence.
- Outbound connectivity: a direct socket connection to the reserved test
  address in a matching Docker `--network none` namespace failed with
  `ENETUNREACH`. The loopback fixture remained reachable.
- Process isolation remains open. Landlock ABI 8 denied shell execution and
  an out-of-scope read in the launch process. The pinned OpenCode artifact
  failed to initialize under all three attempted allowlisted launches. With
  a read-only binary bind mount, direct exec returned `EACCES` and invoking
  the allowed loader could not read the binary. Copying the pinned executable
  into a disposable image allowed exec, but Bun `1.4.4` aborted immediately.
  [TASK-16031](../../backlog/tasks/task-16031%20-%20Qualify-enforced-process-isolation-for-the-Chat-Macros-ACP-proof.md)
  tracks finding and testing a compatible launch policy or another pinned agent.

## Jobs Probe

The opt-in smoke mode uses a separate worker process, an isolated SQLite Jobs
database, and a disposable Docker container with a synthetic loopback provider.
The evidence file separates measured observations from the nine certification
booleans. A partial result exits nonzero.

On 2026-12-04, the worker completed one Jobs record, opened a real OpenCode
1.19.6 session, captured the expected text from the scripted stream, received a close
acknowledgment, and verified absence of its exact Docker container. The Go
runner was rebuilt from the reviewed source with `-trimpath -buildvcs=false`.
Its SHA-256 was
`e1b0cf5c02eb6464a8b97984903a60d541de6f699a58e269ac3609d52f1a8a00`.
The pinned OpenCode executable's SHA-256 was
`0dc19cfbfaa07fbde5a8b574aab2319e898e2215a138618d7a7bd41ae7dee567`.
The command exited 1 with `owner_proof_unimplemented`; all nine certification
checks stayed false. The prior run stopped before initialization because the
bridge incorrectly resolved a host repository path from its container mount.
It also verified container absence; the mount case now has a regression test.

Set `TLDW_ACP_PROOF_ASSETS` to a trusted directory containing the independently
verified `opencode-1.19.6/opencode` and Linux arm64 `tldw-agent-acp` binaries.
Set `TLDW_ACP_PROOF_RUNNER_SHA256` to the reviewed runner's digest and
`TLDW_ACP_PROOF_DOCKER` and `TLDW_ACP_PROOF_DOCKER_SOCKET` to the absolute paths
of the trusted Docker CLI and its local Unix socket. The pinned image must be
available locally; the probe does not pull images. With the repository venv
active, use a new evidence path for each independently reviewed run:

```bash
python Helper_Scripts/Testing-related/acp_certification_smoke.py \
  --agent-profile opencode --macro-runtime-proof --run --evidence-output "$ACP_PROOF_OUTPUT"
```

If the result reports unresolved cleanup, retain the private evidence directory.
With the same Docker CLI and socket, recover the scoped container without
launching a replacement:

```bash
python -m tldw_Server_API.tests.Chat_Macros.acp_proof_helpers --recover "$ACP_PROOF_OUTPUT.work"
```

## Gate State

Stage 1 real-runtime feasibility is **passed** for the single pinned Linux
arm64 Landlock configuration (`launch_fingerprint`:
`a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27`) recorded
above. All nine checks (`cross_process_control`, `prompt_only`,
`process_io_isolation`, `egress_isolation`, `turn_barrier`,
`history_bootstrap`, `scoped_teardown`, `owner_loss`, and `parent_isolation`)
were measured in a single end-to-end Jobs/AuthNZ-API run with an isolated
synthetic provider.

### Historical Stage 1 Gate Snapshot (commit `70acc1830f`)

At the Stage 1 checkpoint (prior to Stages 2–5 implementation):
- No production `MacroRuntimeProfile` was registered or enabled in application
  configuration.
- Public linked ACP dispatch, Stage 2 durable lifecycle/capacity migrations,
  and retained-session UI had not yet started.
- The offline `build_launch_fingerprint` and `is_macro_runtime_eligible` gate
  remained fail-closed and required an exact 64-character lowercase SHA-256
  match against a reviewed configuration.
- Proof-harness recovery (`acp_proof_helpers --recover`) validated exact Docker
  container and private socket cleanup without replaying creation; production
  adapter reconciliation was deferred to Stages 2–3.

Verification (on commit `70acc1830f`):
- Python regressions: **558 tests passed** (`122 passed` across
  `test_acp_proof_auth.py`, `test_acp_live_proof_harness.py`, and
  `test_acp_owner_transport.py`; `436` across `test_acp_proof_isolation.py`,
  `test_acp_runtime_proof.py`, `test_chat_macros_api.py`, `Chat_Macros/unit/`,
  `Chat_Macros/property/`, `test_acp_health_routes.py`, `test_stdio_adapter.py`,
  and `test_acp_certification_smoke.py`, with `test_macro_executor.py` verified
  `42 passed` standalone after a host-load timing flake in the parallel run).
- Go (`tools/tldw-agent`): `go test ./internal/acp/... ./internal/config/...`,
  `go vet ./internal/acp/... ./internal/config/...`, and
  `./scripts/verify-local-build.sh` all passed.
- Lint & security: `ruff check` and `ruff format --check` clean on all 15
  touched `tldw_Server_API/` files (one pre-existing `I001` import-order issue
  remains in unchanged `Helper_Scripts/Testing-related/acp_certification_smoke.py`);
  Bandit reported **0 findings** on all 10 changed non-test Python files and
  all 7 changed test files (`-s B101`); `git diff --check origin/dev...HEAD`
  clean.

## Stage 5 Release Verification Status

Stage 5 binds the historical Stage 1 live proof above (`docker_linux_arm64_landlock`,
`opencode 1.19.6`, `launch_fingerprint`:
`a9629447739eda0a2b0c08dd7a7e56b13f1d20b41e16fc06473262dbe7a5af27`) to the
completed Stage 1–5 codebase on branch `feat/chat-macros-acp-stage5`:

- **Production enablement remains fail-closed:** Zero production
  `MacroRuntimeProfile` instances are registered or enabled in
  `tldw_Server_API/app/`, `get_acp_linked_session_service()` returns `None`,
  and `tldw_Server_API/Config_Files/config.txt` ships no positive default linked
  capacity caps.
- **Host platform limitation:** The live Linux arm64 Landlock runtime proof
  cannot be re-run directly on the macOS Darwin development host. Enabling any
  production `MacroRuntimeProfile` on Linux requires re-running the pinned live
  proof harness on that exact target version, binary digest, image, and
  configuration per [ADR-136](../ADR/136-chat-macros-acp-history-only-restore.md).
- **Automated release verification (measured on `feat/chat-macros-acp-stage5`, commit `7976c108807`):**
  - **Property & stateful model checks (`test_acp_lifecycle_properties.py`):**
    Hypothesis `ACPLinkedLifecycleStateMachine` (`25` examples × `18` steps)
    plus `4` `@given` suites (`25`, `100`, `8`, `100` passing examples).
  - **Crash-window & multi-cycle E2E suite (`test_acp_retention_lifecycle.py`):**
    `10` deterministic integration tests covering failed stop capacity retention
    across DB-only session closure, claim/enqueue/record-runtime/head-CAS/barrier
    crash windows, multi-cycle public-route retention/expiry, and purged saved
    sessions without `acp_history_expires_at` (`409 history_not_restorable`).
  - **Full backend, compatibility, socket-proof & PostgreSQL parity suites:**
    `778` passed across Chat Macros unit/property/API/restore/retention-lifecycle/
    runtime-proof, ACP linked history/store/capacity/persisted reads/sessions DB/
    session store/WS, worker startup, OpenAPI contracts/artifacts (`26/26`), and
    RG route-map/policy consistency; `29` passed across `test_acp_fork_lineage.py`,
    `test_acp_health_routes.py`, and `test_stdio_adapter.py`; `263` passed across
    unsandboxed socket ACP suites (`test_acp_owner_transport.py` `57/57` solo,
    `test_acp_live_proof_harness.py` `51/51`, `test_acp_proof_auth.py` `14/14`,
    `test_acp_proof_isolation.py` `141/141`); and `3` passed / `0` skipped on
    live PostgreSQL v110→v111 & SQLite v104→v105 macro parity
    (`test_pr3071_catalog_reconciliation.py`).
  - **Frontend Vitest & Playwright QA:** `12` suites (`148` tests passing) plus
    Playwright QA at `1440×900` and `390×844` verifying zero horizontal overflow,
    keyboard toggles, disabled linked fork (`linked_session_fork_unsupported`),
    expired transcript clearing, `202 pending` single-call polling, and `409`
    refresh with no auto-retry.
  - **Static, lint & type gates:** `rg_route_map_lint.py` (`policies=45`),
    `check_python_static_ratchet.py --tool ruff` (`54` files, `0` new),
    `--tool mypy` (`31` files, `0` new), `static_lint_suite.py --run` (`117`
    passed), `guard_python_suppressions_and_todos.py`, `check-shared-hooks.mjs`
    (`6,998` files, `0` failures), `tsc --project tsconfig.strict.json`,
    `check-strict-ts-ratchet.mjs`, and `tsc --noEmit` all exit `0`.
  - **Bandit security scans (without `-ll`):** `0` findings in changed lines
    across Stages 1–5; pre-existing untouched-line baselines recorded in
    `/tmp/bandit_TASK_13379_core.json` (`4` total: `events.py:23` LOW `B105`,
    `runner_client.py:548,557,1552` LOW `B110`) and
    `/tmp/bandit_TASK_13379_boundaries.json` (`8` total:
    `ACP_Sessions_DB.py:337` LOW `B105`,
    `ACP_Sessions_DB.py:1876,1881,1917,1935,3073,3351,3435` MEDIUM `B608`), and
    `0` findings on changed test files (`-s B101`).

## Stage 1 Reproducibility & Re-Verification Rules

1. Any change to the pinned agent binary, runner build/version, container
   image, isolation launcher, bridge script, or launch config invalidates the
   measured `launch_fingerprint` and requires re-running the full nine-check
   proof before any Stage 2+ profile registration.
2. Keep raw traces, temporary AuthNZ databases/keys, and downloaded binaries
   out of Git. Only environment variable **names** needed for a chosen provider
   may be recorded; secret values, prompts, and provider output must not enter
   proof receipts or documentation.
3. Obtain explicit approval before installing any external provider or making
   a paid model call.
4. Keep Stage 2 unstarted until explicitly authorized after reviewing this
   Stage 1 proof record.
