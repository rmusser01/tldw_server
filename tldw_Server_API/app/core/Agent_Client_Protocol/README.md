# Agent Client Protocol

Agent_Client_Protocol is the server-side integration layer for ACP-compatible coding and automation agents. It loads agent profiles and runner configuration, starts local or sandboxed runner sessions, streams structured agent events over HTTP/SSE/WebSocket, gates tool calls through permission policy, and adapts MCP transports so ACP sessions can expose tools and artifacts through the API.

## Start Here

- `agent_registry.py` loads global YAML agent profiles, persists dynamic registrations, and reports runtime availability.
- `runner_client.py` is the local stdio runner client and session manager used by the ACP HTTP API.
- `sandbox_runner_client.py` manages sandbox-backed ACP sessions and SSH connection metadata.
- `events.py`, `event_bus.py`, and `consumers/` define and deliver the structured ACP event stream.
- `governance_filter.py`, `permission_decision_service.py`, `permission_tiers.py`, and `tool_gate.py` implement permission decisions around tool calls.
- `adapters/mcp_adapter.py`, `adapters/mcp_transport.py`, and `adapters/mcp_runners.py` bridge ACP sessions to MCP transports and runners.
- Related API surface: `tldw_Server_API/app/api/v1/endpoints/agent_client_protocol.py`, declared under `/acp`.
- Related schemas: `tldw_Server_API/app/api/v1/schemas/agent_client_protocol.py`.
- Related tests: `tldw_Server_API/tests/Agent_Client_Protocol/`.

## Responsibilities

- Register, list, inspect, and health-check configured agent profiles.
- Create, prompt, cancel, close, fork, reconcile, and diagnose ACP sessions.
- Stream agent events, including thinking, tool calls, tool results, file changes, terminal output, permission requests, status changes, token usage, and lifecycle events.
- Launch local runner processes from `[ACP]` config or environment overrides.
- Launch sandboxed runner sessions when sandbox execution is enabled.
- Apply runtime and MCP Hub permission policy before tool execution.
- Record audit, metrics, checkpoint, replay, and health data for ACP activity.
- Expose MCP-backed tools and agent execution modes through ACP adapters.

## Module Map

- `config.py`: ACP runner and sandbox configuration loading, path normalization, argument parsing, and validation warnings.
- `agent_registry.py`: global and dynamic agent profile registry.
- `runner_client.py`: local ACP stdio process client and session orchestration.
- `sandbox_runner_client.py`: sandbox session orchestration and SSH metadata.
- `stdio_client.py` and `stream_client.py` provide lower-level transport clients.
- `sandbox_bridge.py` adapts the synchronous SandboxService for async callers. It uses the configured ACP base image and runtime unless the request overrides the runtime. The service resolves trust, resource and network limits. Each handle identifies a distinct sandbox session and run. The bridge does not stage workspace files or attach a transport.
- Bridge callers own teardown after successful provisioning. A failed or cancelled provision cleans up its session. Snapshot returns the service metadata dictionary. Pass its `snapshot_id` to restore. Restore and teardown return the service booleans. Active runs block snapshot and restore as they do for direct service calls.
- `events.py`, `event_bus.py`: event contracts and in-process fanout.
- `consumers/`: event consumers for audit logs, checkpoints, metrics, replay, SSE, and WebSocket broadcast.
- `governance_filter.py`, `tool_gate.py`, `permission_decision_service.py`, `policy_conditions.py`, `permission_tiers.py`: permission and policy enforcement.
- `adapters/`: ACP adapter implementations, including stdio and MCP support.
- `multiplex/`: protocol and manager support for multiplexed ACP sessions.
- `metrics.py`, `execution_health.py`, `health_monitor.py`: runtime health and metrics helpers.
- `templates.py`, `prompt_utils.py`, `merge_utils.py`, `triggers.py`: prompt, merge, and trigger utilities.

## Template inheritance

When a template name is supplied, resolution walks system, persona and session
scopes in that order. Each path contributes its parents before its own values.
A shared template ID contributes once, at its first appearance. Later layers
retain the existing list union and null-value rules.

A path supports up to 20 parent links. A cycle, an overlong path or a malformed
configuration raises a resolution error. A missing parent logs a warning and
leaves the available portion of the chain intact. The runtime policy service
logs database resolution errors before its existing flat-template fallback.

## How It Connects

- FastAPI routes in `agent_client_protocol.py` use AuthNZ dependencies and scoped permission guards for agent, session, run, task, SSE, and WebSocket operations.
- ACP session state and audit data connect to DB management modules such as `ACP_Sessions_DB`.
- `runner_client.py` and `sandbox_runner_client.py` connect to the Sandbox module for isolated execution and to runtime policy services for permission handling.
- MCP adapter files connect ACP sessions to MCP transports, tool presentation, and LLM-driven or agent-driven MCP runs.
- Async prompt execution connects to the Scheduler task surface through the ACP endpoint.
- Workspaces and orchestration code consume ACP capabilities when binding agents to workspace tasks.
- Metrics, checkpoints, replay helpers, and audit consumers observe the event bus rather than duplicating runner logic.

## Architecture Notes

### Core Flow

- Profile and runner discovery starts in `agent_registry.py` and `config.py`; endpoint handlers resolve the profile, call `get_runner_client()`, then delegate session creation, prompt sending, cancellation, fork, reconcile, or diagnostics to `runner_client.py`.
- Local sessions are stdio process sessions. Sandboxed sessions are selected by runner configuration and routed through `sandbox_runner_client.py`, which owns sandbox lifecycle, SSH metadata, and bridge setup.
- Each sandbox manager admits up to four synchronous lifecycle operations at a time to the event loop’s thread pool. Stream handling, port reservations and session publication stay on the loop. A session becomes visible after its control record is stored.
- Cancellation while queued skips the operation. Once a worker starts, cancellation waits for its result so the manager can unwind acquired resources. Shutdown waits for pending opens to finish cleanup. A stalled backend can delay these waits. Failed restores release the local transport and keep the existing run and control record available for retry.
- Session output is normalized into ACP event objects in `events.py`, published through `SessionEventBus`, and consumed by audit, checkpoint, metrics, replay, SSE, and WebSocket consumers under `consumers/`.
- Scheduled ACP runs use the core Scheduler handler `app/core/Scheduler/handlers/acp.py`; keep that payload contract aligned with the endpoint run creation path.

### State And Data

- Durable session, run, checkpoint, replay, and permission decision state lives in `DB_Management/ACP_Sessions_DB.py`; do not add side stores for ACP lifecycle data without also updating migration and persistence tests.
- Permission decisions flow through `permission_decision_service.py` into the `permission_decisions` table, so tool gates can reuse user-scoped allow/deny decisions across requests.
- Event payloads may carry file paths, terminal fragments, tool arguments, and generated content. New consumers must preserve redaction and audit expectations before fanning events to clients.

### Standalone adapter factory

The exported `AdapterFactory` is an opt-in registry for Python integrations.
Register `StdioAdapter` under `stdio` before calling `create("stdio")`. The
server API uses its local and sandbox runner managers directly. Use those
managers for server-owned sessions, governance, permissions and replay.

For a standalone session, start a dedicated `ACPStdioClient`, call
`initialize` and `session/new`, then connect with the returned session ID
and `protocol_config={"client": client}`. The adapter owns that client's
notification handler and closes the client on disconnect. It leaves request
handling and permission ownership unchanged.

- `send_prompt` accepts native content blocks or role/content messages. It
  awaits the `session/prompt` reply. Matching `session/update` notifications
  stream through the event callback in order, independently of reply delivery.
  Assistant text chunks carry `is_partial=True`. RPC errors reach the caller.
- `cancel` sends one `session/cancel` notification for the active attempt.
  A timeout or cancelled caller also requests Stop. Admission stays occupied
  until the actual reply or transport closure. Configure `timeout_sec` through
  `PromptOptions` or use the client's default deadline. Zero disables the deadline.
- `max_tokens`, extra prompt options and `send_tool_result` raise
  `NotImplementedError`. ACP tool requests receive their replies through the
  existing JSON-RPC request handler.

### Python transport lifetimes

`ACP_RPC_TIMEOUT_SECONDS` bounds an ordinary RPC from write through reply. A
per-call timeout of zero lets an owned prompt continue until its actual reply
or connection loss. Reader shutdown and broken writes settle outstanding calls.
Late replies to cancelled calls are ignored.

Each transport admits up to 64 suspended or queued provider callbacks. Crossing
that limit closes the connection. Each WebSocket subscriber has a FIFO for
session updates, permission requests and direct command replies. If its queue
reaches 64 waiting messages and another arrives, the server disconnects that
subscriber with code 1013. Other subscribers continue receiving events. When the
last reviewer disconnects, outstanding permission requests resolve as cancelled.

### Security And Operations

- Tool execution crosses both ACP governance and MCP policy boundaries. Changes to tool approval should move through `governance_filter.py`, `tool_gate.py`, and `permission_decision_service.py` together.
- Permission requests are asynchronous and can time out. Treat missing or expired approval as denial unless a policy layer explicitly grants the call.
- Sandbox-backed runners inherit Sandbox quotas, network policy, runtime selection, and SSH port limits; endpoint success does not guarantee the runner process can start.

### Extension Checklist

- New runner transport: update `adapters/base.py` plus the concrete adapter, `runner_client.py` or `sandbox_runner_client.py`, endpoint schemas, and runner/session tests.
- New event consumer: add the consumer under `consumers/`, wire it to the event bus path, and cover fanout plus redaction behavior in `tests/Agent_Client_Protocol/`.
- New permission behavior: update `governance_filter.py`, `tool_gate.py`, `permission_decision_service.py`, ACP endpoint tests, and MCP runner tests if tools are surfaced through MCP.

## Webhook delivery and retries

The ACP webhook receiver verifies the provider signature and owner on every
request, including retries. Each trigger admits up to 60 distinct deliveries
in a sliding minute. Set `ACP_WEBHOOK_MAX_PER_MINUTE` to a positive integer
to override that limit on all replicas. Excess new deliveries receive HTTP 429.

Receipts in the shared ACP sessions database (schema 20) last five minutes.
All replicas must use the same SQLite file (`ACP_SESSIONS_DB_PATH`) and the
same Scheduler queue for this guarantee. Separate copies do not coordinate.
Upgrade replicas together because older binaries refuse newer schemas.

GitHub delivery IDs identify retries, with the verified signature as fallback.
Slack and generic deliveries use the verified timestamp-bound signature, so
re-signing a message with a different timestamp counts as a new delivery.
The receipt stores a digest of this identity and an opaque Scheduler key.
A completed retry returns the original task ID. An in-flight retry receives
HTTP 503. Failed submissions can retry immediately in the original rate slot.
After 60 seconds an abandoned claim can be retried with the same Scheduler key.
The next admission prunes expired receipts across triggers. Deleting a trigger
removes its receipts.

## Extension Points

- Add a new runner transport by starting with `adapters/base.py`, `stdio_adapter.py`, and `mcp_transport.py`.
- Add a new event sink by implementing a consumer under `consumers/` and wiring it to `event_bus.py`.
- Add or adjust agent profile fields in `agent_registry.py` and `schemas/agent_client_protocol.py`.
- Change tool permission behavior by inspecting `governance_filter.py`, `tool_gate.py`, and `permission_decision_service.py` first.
- Extend sandboxed execution through `sandbox_runner_client.py` and `sandbox_bridge.py`.
- Add endpoint behavior in `endpoints/agent_client_protocol.py` only after checking the session manager and schema contracts.

## Testing

### Optional MCP result-context experiment

`MCPAdapter` accepts an experimental `mcp_tool_result_policy` in
`AdapterConfig.protocol_config` for **LLM-driven MCP orchestration**. It defaults
to `{"mode": "off"}`. This is an embedding interface: the project currently
defines `LLMCaller` but does not supply a concrete production caller here.
These options are not new REST agent-profile fields and do not intercept native
Claude/Codex ACP sessions.

```python
# Add to an existing llm_driven protocol_config with llm_caller and tool_gate.
protocol_config["mcp_tool_result_policy"] = {
    "mode": "excerpt",          # off | excerpt | worker
    "min_input_bytes": 8192,
    "max_output_bytes": 4096,
    "max_retained_bytes": 4_194_304,
    "max_worker_input_bytes": 32_768,
    "worker_timeout_seconds": 10.0,
}
```

`excerpt` ranks fixed source segments using up to 128 unique terms from the
first 8192 characters of the current question. It case-folds each segment once
and yields/checks cancellation every 64 segments. Evidence missed by these
scoring limits remains available through exact source reads.
Successful worker selection skips deterministic ranking. `worker`
requires an explicit `mcp_result_worker` implementing `LLMCaller` and
`mcp_result_worker_provider` equal to `mcp_llm_provider`. The embedding caller
must bind the approved credentials, provider/model and egress policy; declaring
provider names does not authenticate arbitrary caller code. No provider or
model is automatically selected or contacted. Configure the worker's generation
token limit in its caller implementation. The worker receives only text from
the latest user turn and numbered source segments. The runner assembles only
the prefix it needs from multipart questions.
The worker returns JSON with a single field containing segment IDs. Only
server-held text is admitted to context. Optional numeric `LLMResponse.usage`
is recorded in comparison metadata; absent usage remains unknown.

Enabled runs expose `tldw_read_tool_result(source_id, offset=0, limit=512)` for
exact follow-up reads. Offsets and limits count characters; every excerpt/read
is additionally bounded by UTF-8 output bytes. Reads reauthorize the original
tool and its original approved arguments through `ToolGate`. Sources expire at
the end of each run. The reserved tool name must not collide with a server tool.
Failed tool results, small results, and responses without an explicit first
MCP text block pass through. When the retained-source budget is exhausted,
the original result passes through with `storage_limit` metadata. Thus this is
an evidence-selection experiment, not a hard total-context or memory quota.
Internal reads are excluded from run-first first-tool and typed-tool fallback
counters, so a reread cannot replace a later real fallback in those metrics.

Original `TOOL_RESULT` event payloads remain available to existing consumers.
The accompanying `metadata.result_context` records sizes, exact source ranges,
the selection outcome, and available worker measurements without source text.
Worker error, independent worker cancellation, timeout, invalid selection and
oversized input use deterministic excerpts. Cancellation of the run or caller
task propagates and cancels outstanding worker work. Request construction checks
the encoded byte budget incrementally and yields while encoding. A request
rejected before encoding finishes has unknown `worker_request_bytes`; dispatched
requests report the exact encoded messages size, including nested JSON escapes.
Source and worker response bytes are counted in bounded chunks. Rereads reuse
the original source byte count. Cleanup waits at most 100 ms beyond the worker
deadline, then cancels again. Injected
callers must cooperate with asyncio cancellation; arbitrary caller code cannot
be forcibly terminated by an asyncio task. The source store is explicitly
cleared in a run-level `finally`, including callback failure/cancellation.
If selection is cancelled after a tool has completed, the runner records the
cancelled outcome and emits that tool's raw result exactly once before
propagating cancellation. That event has no selection metadata because
preparation did not finish.

Run the no-network fixture replay from the repository root:

```bash
source .venv/bin/activate
python -m Helper_Scripts.benchmarks.acp_tool_result_experiment > /tmp/acp-result-comparison.json
```

The default worker is labeled `fixture_oracle` and knows the expected evidence.
It verifies policy/recovery mechanics, **not model quality or total cost savings**.
Evidence scoring checks actual returned source excerpts; generated headers and
read instructions cannot satisfy an expected source quote.
Use `--dataset cases.jsonl` for rows containing `id`, `question`, `text`, and an
exact `expected_quote`. `--worker-factory module:factory` explicitly loads a
trusted local factory returning a configured `LLMCaller` for real extraction
replays. There is no main-model call in this replay. Before rollout, compare
full agent tasks across the three arms, including both models' billed and cached
tokens, p50/p95 latency, task success, valid citations and additional reads.

Design and rollout details: `Docs/Design/ACP_Tool_Result_Context_Experiment.md`.

- Unit and API coverage lives under `tldw_Server_API/tests/Agent_Client_Protocol/`.
- The test suite includes endpoint, WebSocket, session store, run handler, sandbox runner, governance filter, tool gate, MCP adapter, MCP runner, MCP transport, event bus, audit, metrics, and trigger tests.
- When changing endpoint contracts, also inspect `test_acp_endpoints.py` and `test_acp_websocket.py`.
- When changing tool permission behavior, inspect `test_governance_filter.py` and `test_tool_gate.py`.

## Gotchas

- `runner_cwd` and relative `HOME` values are resolved relative to `Config_Files`, not the process working directory.
- Empty or missing `runner_command` leaves ACP sessions unable to launch even when routes import successfully.
- Permission requests can time out and be denied by policy; do not assume tool calls proceed after an event is emitted.
- Sandbox configuration includes execution quotas, network policy, and SSH port ranges that affect session startup.
- Event payloads can include file paths, terminal output, and raw session data; keep redaction and audit behavior in mind when adding consumers.
