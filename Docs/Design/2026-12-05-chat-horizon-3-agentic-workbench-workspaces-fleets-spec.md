# WebUI `/chat` Horizon 3 Design Spec — Agentic Workbench, Workspaces, Diffs, PTY Terminals & Parallel Fleets

**Date:** 2026-12-05  
**Status:** Active Specification (`TASK-16009`–`TASK-16017`)  
**Governing ADRs:** [ADR-121](../ADR/121-chat-horizon-3-acp-d5-transport-execution-host-and-agent-workbench.md), [ADR-097](../ADR/097-webui-chat-workbench-consolidation-and-offline-shell.md), [ADR-098](../ADR/098-chat-horizon-2-local-canvas-traces-and-voice-turn-contract.md), [ADR-016](../ADR/016-acp-session-and-orchestration-persistence.md), [ADR-041](../ADR/041-scheduled-agent-execution-feasibility.md), [ADR-050](../ADR/050-native-chat-fork-storage-lifecycle.md), [ADR-092](../ADR/092-postgresql-skills-registry-owner-boundary.md), [ADR-096](../ADR/096-webui-home-control-center-and-multi-persona-hub.md)

---

## 1. Scope & Parity Matrix Coverage

Horizon 3 closes the remaining **31 primary Agent, Workspace, Execution, and Lesson parity rows** (`A01–A16`, `W01–W08`, `X11–X12`, `F01/F03/F08`, `C03/C10`) plus extensions to `C04`, `B01–B03` (agent-created child routing delta), and `D01/D06` (child/cache spend and ACP run recovery), bringing WebUI `/chat` from `43 / 90` to **`74 / 90` (82%)** while preserving the calm writing space established in Horizons 0–2.

### Explicit Non-Goals (Out of Scope for Horizon 3)
- `ChaChaNotes_DB` schema migrations (`v85` SQLite / `v90` PG remain locked).
- Public native server Fork UI (`B01–B03` asset lifecycle under `ADR-050` H2) and Sync v2 (`D4` / `F04`, `F06`, `F07`).
- Scheduled Agent background execution (remains fail-closed `draft_only` per `ADR-041`).
- Extension Sidepanel `/agent` removal (remains isolated for extension-only Native Messaging).

---

## 2. Backend Contracts (`H3.0`–`H3.4`)

### 2.1 `H3.0` P0 Security & Correctness Fixes
- **`GET /api/v1/workspaces/{workspace_id}/instructions`:** Read canonical `workspace_project_roots` DB keys (`backend` and `absolute_root`) with fallback to legacy synthetic keys (`kind`/`root_kind`, `host_path`/`path`).
- **PostgreSQL Forced RLS:** Add explicit per-table `ENABLE + FORCE ROW LEVEL SECURITY` policies (`USING` + `WITH CHECK`) in `pg_rls_policies.py` for `workspace_project_roots`, `workspace_operations`, `workspace_runtime_bindings`, `workspace_file_inventory_scans`, and `workspace_file_inventory_items`.
- **`ADR-050` Close Fence on ACP Sessions:** `POST /api/v1/acp/sessions/new` checks `workspace.native_chat_admission_closed` / `deleted` when `workspace_id` is supplied and rejects with `409 Conflict` (`code: "workspace_closing"`).

### 2.2 `H3.1` Hard Gate `D5` — 4-Layer Non-Blocking ACP Transport
1. **Go `tools/tldw-agent` (`conn.go`, `runner.go`, `terminal.go`):**
   - `Conn.Run()` dispatches incoming JSON-RPC requests onto a bounded worker pool (rejecting overflow with `-32001` `"runner overloaded"` without blocking reader), keeps responses and `session/cancel` notifications on a reserved immediate fast path, and calls `markClosed(err)` on unmarshal/send errors.
   - `session/new` and `session/close` use bounded timeouts and never invoke `Process.Wait()` on the upstream reader goroutine.
   - Downstream `handlePermissionRequest`, `handleFSWrite`, `handleTerminalCreate`, and `handleTerminalWait` never block `downstream.Run()`; `TerminalManager.WaitForExit(ctx, id)` honors cancellation.
   - `sessionPromptOperation` carries an attempt/generation token; delayed `session/cancel` carrying an older generation cannot cancel a successor attempt.
2. **Python Layer 2 (`stream_client.py`, `stdio_client.py`, `sandbox_runner_client.py`):**
   - `ACPStreamClient.feed_bytes()` dispatches incoming requests via bounded non-blocking tasks (eliminating the 300s sandbox stdout freeze).
   - `ACPStdioClient` tracks bounded parallel incoming requests keyed by `(session_id, rpc_id)` so concurrent permissions and `ask_user` cards do not collide.
3. **Python Layer 1 (`ACP_Sessions_DB.py` v17, `runner_client.py`, `agent_client_protocol.py`):**
   - Persist durable `session_attempts` (`attempt_id`, `session_id`, `generation`, `command_id`, `status`, `stop_reason`, `started_at`, `settled_at`) and `pending_decisions` before downstream dispatch.
   - Removing a WS observer (`finally:`) detaches the socket only and **never** calls `client.cancel(session_id)`.
   - Zero-observer permissions park with server deadlines and replay on WS `connected`; `POST /api/v1/acp/sessions/{session_id}/permissions/{request_id}/decision` provides REST parity; `PermissionDecisionService` enforces exact-input `sha256` grants and revocation.
   - Live runner notifications/permissions/lifecycle publish onto `SessionEventBus` (`last_sequence` reconnect replay, `/acp/multiplex`, SSE, `CheckpointConsumer`).
   - REST and WS prompt admission share unified rate-limit, token quota, budget pre-check, `409 prompt_busy`, and post-prompt runner cancellation on budget exhaustion.

### 2.3 `H3.2` Interactive Agent Controls (`A05–A06`, `A09–A11`, `A15–A16`, `B01–B03` delta)
- **Plan/Todo (`A05`):** Typed `plan_update` frame (`tasks: [{ id, title, status, detail? }]`), strictly distinct from `thought` reasoning.
- **Ask-User (`A06`):** `ask_user_request` / `ask_user_response` (WS + REST), choices + optional free text, zero silent preselection, attempt/generation fenced, timeout expiry denies/cancels safely.
- **Steer / Redirect / Dispatch Hold (`A09–A10`):** Distinct commands from ordinary `prompt`; `steer` queues for next safe model boundary and never satisfies an approval; `redirect` interrupts eligible generation preserving completed tool calls; `dispatch_hold` pauses new dispatches without marking active work cancelled.
- **Agent-Created Child Routing (`09-23` P1 delta):** Resolve requested provider/model/preset **before** child creation, persist full generation snapshot, reject invalid routes without creating empty chats, and enforce child-scoped consent.
- **Usage & Hooks (`A15–A16`, `D01`):** Cache-aware + child token/cost aggregation (`estimated_cost_usd: null` renders `"Unknown"`), plus bounded pre/post-tool lifecycle hooks and SSRF-checked (`ADR-026`) best-effort outbound webhooks.

### 2.4 `H3.3` Workspaces, Scratch, Diffs/Undo, Persistent PTY & Fleets/Worktrees (`W01–W08`, `A12–A14`)
- **Persistence:** Additive `orchestration.db` schema v5 (`fleet_children`, `supervisor_mailbox`, `scratch_workspaces`, `turn_diff_snapshots`, `turn_diff_feedback`, `subagent_worktrees`, `agent_lesson_proposals`).
- **Private Scratch (`W02`):** Per-session isolated scratch root (`POST /api/v1/workspaces/scratch`) with explicit attach-later promotion to a canonical Workspace.
- **Per-Turn Diffs & Guarded Undo (`W07`):** Pre/post-turn unified diffs (`filesystem_diff.py`) + SHA-256 preimages (`filesystem_receipts.py`) + anchored hunk/line feedback + guarded Undo returning `409 file_modified_since_turn` if user modified the file after the turn.
- **Persistent PTY & User-CLI Lane (`W05–W06`):** `PTYSessionManager` (`terminal_id`, ring-buffer scrollback, `from_seq` replay, `resize`, `signal`, explicit close with incomplete-cleanup reporting) separating `user_cli` from `agent_shell` so model prose can never inject commands into user terminals.
- **Async Fleets & Survivor Worktrees (`A12–A14`, `W08`):** Parent-child subagent spawn/cancel/steer/follow-up, per-fleet concurrency/budget caps, child-outlives-parent single-delivery supervisor mailbox auto-wake, and survivor Git worktree `list`/`diff`/`apply` (base-commit & dirty-tree checked)/`discard`.

### 2.5 `H3.4` Agent Lessons & Skill/Instruction Promotion (`X11–X12`)
- **Ordinary Notes (`X11`):** Proposals bind `actor_role`, target Note `expected_version`, and `payload_sha256`. Backend rejects subagent foreground commit (`403 subagent_cannot_commit_lesson`) and stale replays (`409`).
- **Promotion (`X12`):** Revalidates bound workspace root & instruction file `sha256` before updating `AGENTS.md`/`CLAUDE.md`/`INSTRUCTIONS.md`; Managed Skill updates use `SkillsService` `If-Match` and require explicit owner re-trust (`POST /api/v1/skills/{name}/trust` binding `version` + `content_sha256`) under `Context_Integrity`.

---

## 3. Frontend Architecture (`H3.5`–`H3.7`)

### 3.1 `H3.5` `D3` Browser Execution Host & Live Attention
- Mounted once in `apps/tldw-frontend/pages/_app.tsx` (beside `IndependentBuddyHost`) and `apps/packages/ui/src/entries/shared/options-app.tsx` (`AppShell` `extras`) outside route children.
- Uses `SharedWorker` when supported with transparent `BroadcastChannel` + `navigator.locks` fallback (`capabilityMode: "shared_worker" | "tab_fallback"`).
- Owns all ACP WebSockets (`last_sequence` replay), PTY WebSockets + scrollback ring buffers, fleet streams, and `(attemptId, hostGeneration, sequence)` compare-and-set fencing.
- Fixes `useACPAgents.ts` canonical auth and projects live multi-run approvals, `ask_user` (`"Needs input"`), failed, and running parent/child runs into `ChatSidebar` `NeedsAttentionSection`, routing clicks to `/chat?chat=<id>&session=<acpId>`.

### 3.2 `H3.6` Zone 3 Controls & Slash Grammar
- Calm-by-default: renders `null` when idle/unbound.
- Mounts `AgentPlanStrip`, `AgentPinnedDecisionSlot` (Scoped Approval, Ask-User, Foreground Lesson Review), and `AgentLiveRunBar` (`Steer | Redirect | Queue | Stop | Hold` + `D6` context-epoch adoption banner) inside `/chat` composer dock.
- Extends `useSlashCommands.ts` with hyphenated Console grammar (`/steer`, `/redirect`, `/stop`, `/skill`, `/mcp`, `/cli`, `/lesson`) and two-Enter literal send for unknown slash commands (`C03`).

### 3.3 `H3.7` Zone 4 Agent Tabs & Route Consolidation
- Extends `PlaygroundWorkbenchSlot.tsx` (`inspect | canvas | side-chat | changes | terminal | fleet`), conditionally surfacing agent tabs when bound/opened while maintaining `>= 520px` center-stage floor at `1024px`.
- Reuses `xterm` + `@xterm/addon-fit` (fixing `ACPWorkspacePanel.tsx` `\\r\\n` bug + adding `ResizeObserver`), `parseDiff` + `diff-worker-client.ts`, and `useWorkspaceStore`.
- Adds Workspace/Scratch switcher + Source Browser (`Browse`/`Stage`/`Unstage` + `"Send with staged context"`) + `inheritedAssistant` scope binding inside `/chat`.
- Converts WebUI `/chat/agent` → `/chat?mode=agent` and `/chat-workspace` → `/chat?workspace=<id>` redirects, migrates `"chat-workspace"` shortcut IDs via `ui-settings.ts` `legacyMap`, and updates route metadata/governance suites while keeping Extension Sidepanel `/agent` intact.
