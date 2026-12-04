# Chat Macros ACP Runtime Proof: TASK-13379

Status: Task 1 offline candidate inventory and eligibility contract only.
Stage 1 remains **In Progress**; real proof is pending in Task 2. This document
is not a runtime certification or an eligibility allowlist.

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

## Gate State

All nine required checks remain **unverified**: `cross_process_control`,
`prompt_only`, `process_io_isolation`, `egress_isolation`, `turn_barrier`,
`history_bootstrap`, `scoped_teardown`, `owner_loss`, and `parent_isolation`.
No `MacroRuntimeProfile` is registered as eligible. The eligibility model and
tests are only a fail-closed contract; test fixtures are not proof evidence.
The offline `build_launch_fingerprint` binds profile key, agent and runner
versions, backend and a caller-supplied trusted complete config fingerprint.
The eligibility gate requires an exact match in lowercase 64-character SHA-256
hex format; matching placeholders are rejected.
No actual launch fingerprint is claimed for this candidate: the measured runner
build and enforced launch configuration are not yet known.

The current `ACPRunnerClient` keeps session owners and update queues in process
memory. A separate API process has no established authenticated attach/control
route to a Jobs-owned child. Its `create_session` returns a session ID only after
the underlying create call; an interrupted create has no demonstrated durable
reconciliation identity. A proof run cannot safely retry uncertain creation.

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
