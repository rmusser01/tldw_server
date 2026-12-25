# MCP Unified Documentation

> **Current state:** Unified MCP is embedded in TLDW Server today. The standalone package/gateway is planned but not shipped in this tree yet. Use the TLDW Server launch path unless a future release explicitly says the standalone gateway is available.

The MCP Unified stack is the production Model Context Protocol surface that ships with TLDW. Use this directory as the starting point for all current development, deployment, and client-integration work.

## Which Path Should I Use?

| Use case | Current path | Status |
| --- | --- | --- |
| Connect MCP clients to TLDW Server | `/api/v1/mcp/status`, `/api/v1/mcp/request`, `/api/v1/mcp/ws` | Supported embedded TLDW surface. |
| Test a package-local mounted gateway | `/mcp/status`, `/mcp/request`, `/mcp/ws` | Package-local or host-mounted examples only; the embedding app supplies the server process. |
| Run a separate standalone gateway process | None | Standalone gateway is planned but not shipped; there is no supported `serve` command today. |

## Available Guides

- `Developer_Guide.md` - System architecture, extension patterns, testing strategy
- `System_Admin_Guide.md` - Installation, configuration, monitoring, and security hardening
- `User_Guide.md` - HTTP and WebSocket workflows, authentication, troubleshooting
- `Modules.md` - Reference for creating and managing pluggable MCP modules
- `CodeGraph.md` - Native CodeGraph module setup, indexing modes, tools, and operations
- `Governance_Operations.md` - Rollout modes, compatibility guarantees, and runbook for unified governance operations
- `Documentation_Ingestion_Playbook.md` - Step-by-step workflow for ingesting project docs and exposing them through MCP tools
- `Client_Snippets.md` - Minimal JS/Python examples for initialize → tools/list → tools/call
- `Operator_Cheatsheet.md` - Compact command reference for repeat HTTP, WebSocket, batch, session, status, and metrics workflows
- `Adding_Tools.md` - Step-by-step guide to add new tools (modules) and register them
- `External_Federation.md` - Enabling and operating external MCP server federation (read + write policy controls)
- `../../API-related/Tools_API_Documentation.md` - REST facade for listing/executing tools via MCP

## Skills execution status

The embedded server provides the read-only `skills.list`, `skills.get`, and
`skills.render` tools when the `skills` module is enabled. They do not invoke
a model. The separate `skills_runner` module is **disabled by default**.
Its only tool, `skills.run`, can send Skill instructions and arguments to a
provider and incur charges. It accepts a user-owned, integrity-approved,
single-file `SKILL.md` with `context: fork`, user invocation and model
invocation allowed, and no tools, supporting files or model selector.

1. Configure enforcing Context Integrity and a qualified managed completion
   port. Set `MCP_SKILLS_RUNNER_PROVIDER=openai` and `MCP_SKILLS_RUNNER_MODEL`
   to a fixed model. Use the normal provider credential and endpoint settings.
   The host requires `[MCP-Model-Completion]` / `policy_json` with explicit
   accounting, fail-closed governor and output token field settings. See the
   [policy shape](../../../tldw_Server_API/app/core/MCP_unified/tests/test_model_completion_factory.py)
   for an example, not production prices or quotas.
2. Enable MCP Hub policy enforcement and assign an effective profile granting
   both the tool and the Skill. For example:

   ```json
   {"allowed_tools":["skills.run"],"permission_rules":[{"pattern":"Skill(review)","outcome":"ask"}]}
   ```

   Every permission rule must explicitly specify `pattern` and `outcome`.
   Bare strings and mixed string/object lists do not grant runner access.
   For `ask`, attach an active Hub approval policy. Submit the returned
   challenge through the Hub approval-decisions endpoint, then retry with
   the same arguments and scope. A one-time approval is consumed during
   preparation. Use `allow` only for Skills that may run without this extra
   prompt. Tool permissions, write access, governance and rate limits still
   apply. Missing or unmatched Skill rules deny execution. Hub overrides
   replace the rule list; within the effective list, deny wins over ask and
   ask over allow. Gateway-only rules do not grant embedded execution.
3. Set `enabled: true` on the single shipped `skills_runner` entry in
   [mcp_modules.yaml](../../../tldw_Server_API/Config_Files/mcp_modules.yaml)
   or the file selected by `MCP_MODULES_CONFIG`, then restart. Check
   `/api/v1/mcp/status` and `tools/list`. Leave retries at zero. Use 1–32
   concurrent calls, snapshot and cleanup budgets of 1–15 seconds each,
   and a run budget of 1–120 seconds. The module timeout must cover their
   sum plus one second, up to 300 seconds. See the [strict settings](../../../tldw_Server_API/app/core/MCP_unified/modules/implementations/skills_runner_settings.py)
   for prompt, output and response ceilings. Never add secrets, endpoints,
   fallback models or idempotency settings to this entry.

With `idempotencyKey`, shared MCP replay can retain the **entire normalized
success response**, including model output that may reproduce sensitive
inputs. Protect Redis and process-local fallback storage accordingly.
`MCP_IDEMPOTENCY_TTL_SECONDS` defaults to 300 (1–604800). Authorization is
checked again before replay. A changed argument set conflicts with a bound
key; expected failures are not replayed. An edit to the Skill or a change
to the model configuration does **not** invalidate a cached success. Use a
new key for a fresh run. On `/tools/execute`, send `idempotencyKey` beside
`tool_name` and `arguments`, not inside the arguments. A degraded cache or uncertain
finalization does not trigger an automatic second dispatch. Eviction, expiry,
process-local fallback and requests without keys can permit repeat charges.
This is neither durable storage nor exactly-once execution.

## When to Use MCP Unified

- You are contributing new modules, endpoints, or protocol features.
- You are deploying or operating the latest TLDW server builds.
- You want the definitive HTTP/WebSocket contract for the current MCP implementation.
