# Workspace Tool Policy Source Reads Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development. Verify each source read before building a caller.

**Goal:** Load only current, owned policy inputs for the verified Workspace evaluator without treating unavailable data as empty policy.
**Architecture:** Read the existing Hub and ChaCha tables through their owning repositories. Keep the strict readers separate from legacy normalization and return only policy data, with `None` representing unavailable. The evaluator remains pure.
**Tech stack:** Python, JSON, SQLite/PostgreSQL repository abstractions, pytest.
**Spec:** [Workspace Tool Profile Binding](../../Design/2026-12-01-workspace-tool-profile-binding.md), TASK-13246. Follows the [evaluator slice](2026-12-01-workspace-tool-policy-evaluator.md).
**ADR check:** [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md) governs the binding design. This slice introduces no new architecture decision, migration, API, or activation.

## Boundaries

- Treat these inputs as candidate policy data, never as proof of caller identity, eligibility generation, Workspace ownership, or tool admission. Only authenticated callers that already verified scope may choose the owner and Persona IDs.
- Keep binding writes and dispatch off. The public preview needs a trusted visible-tool baseline and review evidence from the current stores. Do not substitute raw caller metadata, a permissively decoded policy, or timestamp-only revision evidence.
- Preserve managed Hub, Persona Live, and existing Workspace reads. No side effects except isolated test fixtures.

## Stage 1: Personal Hub Profile

**Status:** Complete for the SQLite source-read slice

- [x] Add `McpHubRepo.get_workspace_tool_profile_document(profile_id: int, *, owner_user_id: int) -> dict[str, object] | None` in `tldw_Server_API/app/core/AuthNZ/repos/mcp_hub_repo.py`. Use one read of only the document from an active `user` profile with both IDs matching and no linked path scope. Reject invalid IDs and malformed, ambiguous, or non-object JSON without handing the evaluator an empty policy.
- [x] Test current edits, explicit empty document, foreign/non-user/inactive/missing profiles, linked path scope, and invalid JSON in `tldw_Server_API/tests/AuthNZ_Unit/test_mcp_hub_repo.py`. Initial 10-node RED confirmed the missing reader. The complete Hub repo suite then passed on SQLite.

## Stage 2: Current Saved Persona Rules

**Status:** Implemented and verified on SQLite and disposable PostgreSQL

- [x] Add `PersonaStateStore.list_current_persona_policy_rules(*, persona_id: str, user_id: str) -> list[dict[str, object]] | None`. Read from an active owned profile with a single read-only join on both identity and owner. Accept `[]` only for a confirmed active profile with no current rules. Validate native backend flags and positive or explicitly null caps before projecting the five saved rule fields. Reject malformed values instead of coercing them. Keep backend access errors visible to callers.
- [x] The 11 selected new SQLite cases failed at the missing method before implementation. The resulting store tests cover invalid flags, cap, name and owner, tombstones, loss of admission, and read failure. The owner fixture's SQLite case feeds the returned native fields into the evaluator.
- [x] Execute the live PostgreSQL owner fixture. The initial configured local port refused the preflight. On 2026-12-10, the recovered parent stack passed 145 selected tests without skips; the owned policy-read case passed on both SQLite and disposable PostgreSQL 18 using the official fixture. This does not qualify a serving worker.

## Stage 3: Review And Handoff

**Status:** Complete for the source-read draft

- [x] The final combined SQLite selection passed 113 tests, including the evaluator and the reader-to-evaluator test, with 28 cases outside the selection. Compilation passed. Ruff reported six inherited diagnostics and no new findings. The complete raw Bandit comparison found 27 additional test assertions and no new production findings or scan errors.
- [x] The final Docs/Backlog selection passed 229 checks. Configured pre-commit hooks passed.
- [x] Record results and preview/dispatch gates in TASK-13246. Independent re-review verified exponent-overflow rejection, the standalone active tombstone case, and the Persona join-presence marker. The PostgreSQL follow-up above covers the Persona owner fixture; the Hub source-read suite here remained SQLite-only. Preview exposure, binding writes, and live dispatch remain off.

## Preview Handoff

Reuse the current, read-only conversation and Workspace ownership checks in [Chat admission](../../../tldw_Server_API/app/core/Chat/completion_admission.py). For a persisted chat, derive scope from its saved conversation and recheck the saved Persona for that owner. A standalone settings preview must authorize the personal Workspace owner. A Hub row ID, a startup receipt, and client metadata are not authority.

Extract caller-visible discovery from the existing [MCP protocol](../../../tldw_Server_API/app/core/MCP_unified/protocol.py) under the same authenticated scope. Do not run the protocol wrapper to preview: it can touch rate limits, and `canExecute` alone does not establish readiness. Compare the extracted view to normal discovery for the same principal and test zero dispatch, approval consumption, and quota changes. Keep unknown live constraints conditional.

The stores do not yet supply non-reused generations for Hub disable or re-scope, Workspace binding changes, or move-away-and-back. Workspace `version` and Hub `updated_at` are not sufficient review evidence. Design and verify those revisions and redaction before mounting the preview endpoint. The strict readers in this slice return no revision, grant, or authorization to invoke a tool.
