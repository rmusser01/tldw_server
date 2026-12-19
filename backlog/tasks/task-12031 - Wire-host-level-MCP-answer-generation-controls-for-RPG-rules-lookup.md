---
id: TASK-12031
title: Wire host-level MCP answer generation controls for RPG rules lookup
status: Done
created_date: 2026-06-26 03:33
dependencies:
- TASK-12030
labels:
- rpg
- mcp
- security
- backend
priority: high
references:
- TASK-12030
documentation:
- Docs/superpowers/plans/2026-06-25-rpg-rules-pack-attachment-retrieval-implementation-plan.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Connect the MCP host/protocol layer to the RPG rules lookup answer-mode governance marker so `rpg.rules.lookup` can generate grounded answers over MCP only after the same token-scope, budget, rate-limit, and chat-completions controls used by REST have been enforced. TASK-12030 deliberately leaves MCP answer mode fail-closed without this trusted marker.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 MCP request preparation or execution records a trusted `mcp_rpg_answer_generation_controls` marker only after chat-completions permission, token-scope, budget, and rate-limit checks succeed.
- [x] #2 `rpg.rules.lookup` with `mode=answer` succeeds over the mounted MCP path when the caller is authorized and controls pass, without callers being able to spoof the marker from tool arguments.
- [x] #3 Unauthorized or over-budget MCP answer-mode requests fail before lookup and before any LLM call.
- [x] #4 Tests cover success, missing chat permission, missing/failed generation controls, and marker-spoofing attempts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Use the existing rules-pack implementation plan. Add failing mounted HTTP tests first, share the REST answer guards and check each executed MCP answer independently, then verify protocol, RPG, static checks, Bandit and documentation. Keep other tools and plain lookup unchanged. ADR assessment for this change: no new decision. Reuse existing authenticated claims and provider accounting under Docs/ADR/052-mcp-admin-claims.md and Docs/ADR/075-native-messages-and-mcp-tools-use-the-provider-recorder.md. No new credential or quota policy.
The red mounted run reproduced six cases denied by the missing host checks. Extracted REST admission into API_Deps/rpg_answer.py. HTTP dispatch binds an identity-checked guard for single, batch and shortcut routes. The tool runs it after domain checks, before opening resources, and copies the context to prevent approval of batch siblings. README updated. All 155 targeted RPG API, MCP, authentication, batch and protocol cases passed. Rechecked nine mounted cases with seeded rules and mocked retrieval/provider for generation. Ruff and the mypy ratchet passed. Application Bandit clean. The test suite has one unchanged B108 for a pre-existing fixture path, verified against dev. TASK-12031.1 tracks the separate integration preview.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Authorized HTTP callers can generate RPG rules answers with the same chat checks as REST. Spoofed, over-budget and unauthorized calls fail before lookup. Hosts lacking generation controls continue to deny answers.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
- [x] #1 Focused MCP protocol/runtime tests pass.
- [x] #2 RPG MCP module tests pass.
- [x] #3 Security/Bandit check on touched MCP/RPG scope is recorded.
- [x] #4 RPG README or MCP docs mention the host-level control path.
<!-- DOD:END -->
