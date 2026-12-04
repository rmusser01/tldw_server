# Chat Macros ACP Runtime Proof: TASK-13379

Status: Stage 1 **Blocked** at the real-runtime gate. The offline eligibility
checks and isolated stdio preflights passed; no profile is certified and
Stage 2 has not started.

## Candidate Inventory (2026-09-27)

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

The nine required checks still need a single end-to-end run: `cross_process_control`,
`prompt_only`, `process_io_isolation`, `egress_isolation`, `turn_barrier`,
`history_bootstrap`, `scoped_teardown`, `owner_loss`, and `parent_isolation`.
No `MacroRuntimeProfile` is registered as eligible. The eligibility model and
tests are only a fail-closed contract; test fixtures are not proof evidence.
The offline `build_launch_fingerprint` binds profile key, agent and runner
versions, backend and a caller-supplied trusted complete config fingerprint.
The eligibility gate requires an exact match in lowercase 64-character SHA-256
hex format; matching placeholders are rejected.
Certification still requires the measured launch fingerprint of the integrated
runner, policy, and owner configuration.

The current `ACPRunnerClient` keeps session owners and update queues in process
memory. The private Unix owner transport and bounded ordered capture passed
offline and synthetic separate-process tests. A real API process still needs
authenticated attach/control of a Jobs-owned child, including current authorization,
owner-loss fencing, and an unaffected parent. The proof harness reconciles
its own Docker operation receipt without replay, but that does not establish the
production adapter's reconciliation identity or owner-scoped teardown.

Verification: 222 existing Chat Macros tests, 120 transport/stdio/eligibility
tests, and 74 proof-harness/smoke tests passed. The Go ACP/config tests,
`go vet` on those packages, the full Go local build/test script, and scoped
Ruff and Bandit also passed (two known preflight Ruff rules remain on the
unchanged smoke code).

## Prerequisites For Live Proof

1. Review and pin an actual runner build/version, launch arguments, backend,
   workspace, and an exact launch fingerprint. Reverify after any change.
2. Identify a supported OpenCode configuration that disables built-in and
   agent-local tools, terminal, filesystem, search/git, MCP, and direct host
   process I/O. Verify enforcement outside prompt text with negative tests.
3. Provide a working isolated backend with only the necessary provider channel,
   denied arbitrary egress, an isolated ACP DB/workspace, finite event buffers,
   and a scoped stop acknowledgement.
4. Implement/review the single-owner cross-process attach/control and recovery
   contract before any live child creation. Persist non-sensitive handles before
   prompt; uncertain create/stop must reconcile without blind relaunch.
5. Obtain explicit approval before installing a provider or making a paid model
   call. Only environment variable **names** needed for a chosen provider may be
   recorded; secret values, prompts, and provider output must not enter proof
   receipts or this document.

Task 2 owns the isolated proof harness, certification-smoke integration and actual
cross-process run. Until a real configuration passes all nine checks, required
ACP remains unavailable and public linked dispatch is not authorized.
