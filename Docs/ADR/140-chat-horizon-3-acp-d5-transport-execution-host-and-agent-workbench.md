# ADR-140: WebUI `/chat` Horizon 3 — `D5` 4-Layer ACP Transport, `D3` Browser Execution Host, Workspace PTY/Diffs/Worktrees, Agent Lessons, and Route Consolidation

**Status:** Accepted
**Date:** 2026-12-05
**Backfilled from:** not backfilled
**Decision owner:** User approval of Horizon 3 Implementation Plan (`TASK-16009`–`TASK-16017`)
**Related task:** [TASK-16009](https://github.com/rmusser01/tldw_server/blob/dev/backlog/tasks/task-16009%20-%20Horizon-3.0-Draft-ADR-121-H3-Spec-and-fix-workspace-instructions-RLS-ADR-050-close-fence.md)
**Related spec/plan:** `Docs/Design/2026-12-05-chat-horizon-3-agentic-workbench-workspaces-fleets-spec.md`, `Docs/Design/2026-09-16-chatbook-chat-parity-review-closure.md` (`D3`, `D5`, `D6`), `Docs/ADR/016-acp-session-and-orchestration-persistence.md`, `Docs/ADR/050-native-chat-fork-storage-lifecycle.md`, `Docs/ADR/151-webui-chat-workbench-consolidation-and-offline-shell.md`

## Decision

Establish five durable cross-layer architecture rules for WebUI `/chat` Horizon 3 (Agentic Workbench, Workspaces, Diffs, PTY Terminals, Parallel Fleets, and Agent Lessons):

1. **`D5` 4-Layer Non-Blocking ACP Transport & Attempt-Fenced Ownership:** Every layer of the ACP transport chain (FastAPI WebSocket/REST, Python `ACPStdioClient`/`ACPStreamClient`, Go upstream `Conn.Run`, and Go downstream `Conn.Run`) must dispatch long-running requests (`session/new`, `session/close`, `session/request_permission`, `session/ask_user`, `fs/write_text_file`, `terminal/create`, `terminal/wait_for_exit`) onto bounded worker capacity with explicit overload rejection, keeping responses and `session/cancel` notifications on a reserved non-blocking path. Closing a browser WebSocket detaches an observer only (never cancels the active run); permissions park with stable server deadlines even at zero observers; live notifications publish onto `SessionEventBus` for `last_sequence` reconnect replay; REST and WS share one admission/quota/budget gate (`409 prompt_busy`); and every run/cancel/approval/ask-user/steer/redirect control is fenced by durable `(attempt_id, generation, command_id)`.
2. **`D3` Persistent Browser Execution Host:** WebUI (`apps/tldw-frontend/pages/_app.tsx`) and Extension Options (`apps/packages/ui/src/entries/shared/options-app.tsx`) mount a headless `<BrowserExecutionHost />` outside route children to own ACP WebSockets, persistent PTY streams, fleet child subscriptions, and single-generation compare-and-set attempt leases (preferring `SharedWorker` with transparent `BroadcastChannel` + `navigator.locks` tab fallback disclosing capability scope honestly), so route navigation and Zone 4 tab/drawer switches never drop live streams or terminals.
3. **Persistence Boundaries (`ADR-016` & Zero `ChaChaNotes_DB` Drift):** Keep `ChaChaNotes_DB` schema versions locked (`v85` SQLite / `v90` PostgreSQL). Persist new ACP attempt/decision operational state in shared `Databases/acp_sessions.db` (schema v17) and user-owned fleet, scratch workspace, per-turn diff, worktree, and lesson-proposal state in per-user `Databases/user_databases/<id>/orchestration.db` (schema v5). Enforce PostgreSQL `ENABLE + FORCE ROW LEVEL SECURITY` on all existing `workspace_*` tables in `pg_rls_policies.py` and enforce `ADR-050` `native_chat_admission_closed` fences across ACP session creation and mutating workspace execution routes.
4. **Execution Safety & Authority Separation (`F03`, `W05–W08`, `X11–X12`):** `tldw-agent` remains strictly the server-directed OS/tool executor (never a chat store or sync engine); Scheduled Agents remain fail-closed (`draft_only`) per `ADR-041`. User interactive CLI terminals (`user_cli`) are strictly authority-isolated from model shell tools (`agent_shell`); per-turn Undo requires matching `sha256` file preimages (`409 file_modified_since_turn` on user edits); Git worktree application checks base commits and refuses dirty primary trees; subagents may draft Agent Lessons (`X11`) but cannot foreground-commit Notes (`403`), and promoted Managed Skills (`X12`) require explicit owner re-trust under `Context_Integrity`.
5. **Final `/chat/agent` & `/chat-workspace` Route Consolidation (`ADR-151`):** Retire WebUI `/chat/agent` and `/chat-workspace` (and Extension Options `/chat-workspace`) into canonical redirects to `/chat?mode=agent` and `/chat?workspace=<id>`, migrating saved `"chat-workspace"` shortcuts via `ui-settings.ts` `legacyMap` while keeping Extension Sidepanel `/agent` native-messaging isolation, `/acp-playground` (operator diagnostics), and `/chat-workflows` intact.

## Context

Horizon 0 (`7031f0aa3b`), Horizon 1 (`c30661cc5c`), and Horizon 2 (`f96167745b`) established `/chat`'s calm 3-Zone Workbench, 3-View Conversation Inspector, Sidebar `Needs Attention`, non-destructive Rewind/Compaction, local Canvas revision graphs, multi-attachment staging, Voice `turn_id` settlement, and Safe/Full Semantic Traces (`43 / 90` parity rows delivered/advanced in WebUI `/chat`).

Auditing the live backend and frontend code prior to Horizon 3 revealed blocking architectural defects that prevent safe agent supervision unless solved structurally:
- Go `Conn.Run()` still executes `session/new`, `session/close`, downstream `handlePermissionRequest`, and `terminal/wait_for_exit` synchronously; Python `ACPStreamClient` still freezes sandbox stdout reading on permissions; FastAPI WS disconnect still calls `client.cancel(session_id)`; zero-observer permissions auto-cancel; and live ACP runners never publish to `SessionEventBus`.
- `PlaygroundWorkbenchSlot` unmounts inactive tabs and mobile `<Drawer destroyOnHidden>`, so mounting ACP or PTY sockets inside Zone 4 components would kill live runs and shells whenever a user switches tabs or routes.
- Existing `workspace_project_roots`, `workspace_operations`, `workspace_runtime_bindings`, `workspace_file_inventory_scans`, and `workspace_file_inventory_items` lacked PostgreSQL forced RLS entries in `pg_rls_policies.py`, and `GET /api/v1/workspaces/{id}/instructions` read synthetic `kind`/`host_path` keys instead of real DB `backend`/`absolute_root` columns.
- `origin/dev` already allocates ADRs through `ADR-120`; allocating `ADR-140` avoids rebase number collisions.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Expose Zone 3/4 Approvals, Ask-User, Steer/Redirect, and Fleets before repairing all 4 layers of `D5` | Violates `D5` closure gate: sandbox permissions freeze stdout readers for up to 300s, WS disconnect kills runs, delayed Stop cancels successor attempts, and parallel subagent approvals deadlock shared readers. |
| Mount ACP/PTY WebSockets directly inside Zone 4 tab components (`WorkbenchTerminalPanel`, `WorkbenchFleetPanel`) | Switching from `Terminal` to `Changes` or navigating to `/knowledge` destroys running processes and drops pending approvals; breaks `D3` and `A02`/`W06`. |
| Add Horizon 3 operational tables to `ChaChaNotes_DB` | Unnecessarily churns the locked dual SQLite `v85` / PostgreSQL `v90` schema while `ADR-016` already establishes `acp_sessions.db` and per-user `orchestration.db` as the canonical operational/orchestration stores. |
| Allow model tool calls to share the user's interactive PTY session or allow subagents to commit Notes/Skills directly | Violates `W05`, `X11`, and `X12` authority boundaries: untrusted model output could drive user-authorized shell commands or escalate untrusted skill text into execution authority. |
| Delete Extension Sidepanel `/agent` (`SidepanelAgent`) alongside WebUI `/chat/agent` | Violates `ADR-096`/`ADR-151` WebUI/Sidepanel divergence: Extension Sidepanel `/agent` uses browser Native Messaging (`com.tldw.agent`) which is extension-only. |

## Consequences

- **Calm-by-default preserved:** Unbound everyday chats render zero Zone 3 agent controls and zero Zone 4 agent tabs; `Changes`, `Terminal`, and `Fleet` surface only when a Workspace/Scratch or Agent session is active or explicitly opened.
- **Verified concurrency & durability:** Real compiled Go-binary 4-layer wire tests + `go test -race` certify `D5` concurrency, observer-detach persistence, `SessionEventBus` replay, and attempt-fenced cancellation.
- **Zero new dependencies:** Reuses installed `xterm`, `@xterm/addon-fit`, `diff`, `@monaco-editor/react`, `zustand`, `zod`, and existing `filesystem_diff.py` / `filesystem_receipts.py` / `SkillsService` / `Notes` APIs.
- **Honest platform limits:** Bundled Go runner without `session/load` reports `interrupted/unknown` + effect reconciliation rather than claiming process resume (`A03`); browsers without `SharedWorker` transparently report `tab_fallback` scope.
- **Rebase note:** Local Horizon 2 `ADR-139` will be renumbered above `ADR-140` upon rebase onto `origin/dev` (which owns `098-advisory-ui-design-drift-reporting.md`); `ADR-140` itself will not collide.

## Follow-up

- `TASK-16009` (`H3.0`): `ADR-140`, Horizon 3 spec, `workspaces.py` real-DB instructions fix, PG forced RLS on 5 `workspace_*` tables, `ADR-050` close fence on ACP session creation.
- `TASK-16010` (`H3.1`): Hard Gate `D5` 4-layer non-blocking ACP transport, durable attempts, cancel fencing, and `SessionEventBus` live publication.
- `TASK-16011` (`H3.2`): Backend interactive controls (`A05–A06`, `A09–A11`, `A15–A16`, `B01–B03` child routing, `D01` child/cache spend).
- `TASK-16012` (`H3.3`): Backend Private Scratch, file read/search, per-turn Diffs/guarded Undo, persistent PTY + User-CLI lane, async Subagent Fleets/auto-wake, survivor Git worktrees.
- `TASK-16013` (`H3.4`): Backend Agent Lessons → ordinary Notes & Workspace Instructions / Managed Skill promotion with explicit owner re-trust.
- `TASK-16014`–`TASK-16017` (`H3.5`–`H3.8`): Frontend `D3` Browser Execution Host, Zone 3 Decision Slot & Live Run Bar, Zone 4 `Changes`/`Terminal`/`Fleet`, `/chat/agent` & `/chat-workspace` redirects, and full automated + live multi-viewport verification.
