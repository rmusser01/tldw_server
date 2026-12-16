# MCP Rate Limits - Operations Tuning Guide

This guide explains how to tune MCP Unified rate limits in production.

## Effective settings

1. Enable both `RG_ENABLED` and `MCP_RATE_LIMIT_ENABLED` for MCP admission. Disabling either skips the protocol and tool checks. The MCP switch leaves HTTP ingress and the WebSocket session cap unchanged.
2. Edit the existing `policies` entries in the YAML file selected by `RG_POLICY_PATH`. The embedded MCP limiter loads this file on first use, including when a separate ingress governor uses a database. Restart workers after changes.
3. Use `RG_BACKEND=memory` for a per-process budget or `RG_BACKEND=redis` with a shared `REDIS_URL` across workers.

This example shows the relevant fragment of the policy file. Keep the remaining policies, scopes and route map.

```yaml
policies:
  mcp.default:
    requests: {rpm: 60, burst: 1}
    scopes: [user, client]
  mcp.ingestion:
    requests: {rpm: 10, burst: 1}
    scopes: [user, client]
  mcp.read:
    requests: {rpm: 120, burst: 2}
    scopes: [user, client]
```

Each check consumes one request. A bucket starts with capacity equal to RPM times the burst multiplier (minimum multiplier 1) and refills at RPM divided by 60 per second. In this example an ingestion bucket admits ten immediate requests and replenishes one request every six seconds.

`MCP_RATE_LIMIT_RPM`, `MCP_RATE_LIMIT_BURST` and their category variants such as `MCP_RATE_LIMIT_RPM_READ` and `MCP_RATE_LIMIT_BURST_INGESTION` are deprecated and ignored. Move the intended values into the corresponding policy, converting absolute burst counts to multipliers. Remove the old settings after migration.

## Policy selection

The protocol checks `mcp.default` for a user or client unless the request already passed ingress admission. Tools have a separate key per caller, tool and category. Network use and recognized tool categories take precedence over the tool mapping. Then `MCP_TOOL_CATEGORY_MAP_FILE` overrides matching entries in `MCP_TOOL_CATEGORY_MAP`. Without a mapping, the built-in ingestion tools use `ingestion` and others use `read`.

A missing category policy falls back to `mcp.default`. The governor supplies its standard request defaults when the selected policy lacks a usable request limit.

## Verification

Check `GET /api/v1/mcp/status`. The `rate_limit` object identifies the source and default policy. Its state describes switch settings and the most recent local decision. It does not probe Redis or report per-user capacity.

| State | Meaning |
| --- | --- |
| `disabled` | A switch skips MCP checks. |
| `not_started` | No admission has been attempted by this limiter. |
| `ready` | The governor returned a decision, including a possible denial. Backend fail modes still apply. |
| `unavailable` | The limiter could not obtain a governor decision. Ordinary requests continue. Tools with trusted `rate_limit_fail_closed: true` return `rate_limit_unavailable` before dispatch. |

Check `config_warnings` for `deprecated_mcp_rate_limits`. If a tool uses an unexpected bucket, verify its metadata, exact name and category mapping before changing the policy.

## Security Notes

- Keep the Prometheus endpoint gated by `RequirePermission("system.logs")` / admin-style principals. Do not expose it unauthenticated; use credentials or an ingress/auth proxy for Prometheus scraping on internal networks.

## References

- MCP README (Rate Limits section): `tldw_Server_API/app/core/MCP_unified/README.md`
- Tool mapping file example: `tldw_Server_API/Config_Files/mcp_tool_categories.yaml`
- Metrics Cheatsheet: `Docs/Deployment/Monitoring/Metrics_Cheatsheet.md`
