# Workspace Tool Policy Evaluator Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or superpowers:subagent-driven-development with the test-first steps below.

**Goal:** Give the future Workspace preview and dispatch one read-only narrowing calculation for a verified tool call.
**Architecture:** Add a separate entry point beside the existing Persona evaluator. It receives the server's baseline decision, canonical tool names, and already-loaded policy data. It neither resolves identity nor consumes an approval, a quota slot, or a tool invocation.
**Tech stack:** Python, existing Persona matching, pytest.
**Spec:** [Workspace Tool Profile Binding](../../Design/2026-12-01-workspace-tool-profile-binding.md), TASK-13246.
**ADR check:** The authority decision is [Proposed ADR-121](../../ADR/121-workspace-tool-profile-admission.md). This calculation does not install that authority or require another ADR.

## Boundaries

- Only exact MCP Hub tool names and the existing `allow_silently` and `ask_every_time` modes are supported in the first read-only subset. Combine `allowed_tools`, `tool_names`, and `tool_patterns` as Hub does, but apply the result as an extra ceiling. Reject command patterns, path scope, other modes, and unknown profile fields.
- Apply currently stored Persona MCP rules with the existing name matching semantics. Deny-only rules do not turn into an allowlist. Preserve mandatory confirmation and the smallest matching `max_calls_per_turn`. Leave the existing Live evaluator unchanged.
- `None` for the bound profile document or Persona rules means unavailable, not empty. An explicitly empty profile and an empty Persona rule set can leave an otherwise eligible call unchanged. Saved rule rows must contain explicit allow, confirmation, and nullable cap fields. If a cap applies and the current count is unknown, return conditional, never allow.
- No API, schema, database access, settings writes, execution, policy revision promises, or activation in this slice. The next slice must load an active same-owner Hub profile and saved Persona rules without the legacy JSON or field fallback, and prove authenticated Workspace scope and revision evidence before exposing preview. Enforcement and any non-null writes come later.

## Stage 1: Pin The Behavior

**Status:** Complete

- [x] Extend `tldw_Server_API/tests/Persona/test_persona_policy_evaluator.py` with direct cases for upper deny and ask, deny-only and populated allowlists, canonical aliases, Persona ask, tightest cap, unknown count, and invalid profile or rules. Keep the existing Live cases.
- [x] Run the new cases before production edits. All 37 initial cases failed at the missing `evaluate_workspace_tool_constraints` entry point. Additional RED cases caught an ignored malformed deny, incomplete stored rows, and the inability to retain mandatory confirmation with conditional posture.

## Stage 2: Implement The Pure Calculation

**Status:** Complete

- [x] Add `evaluate_workspace_tool_constraints` in `tldw_Server_API/app/core/Persona/policy_evaluator.py`. Its keyword inputs are `tool_names`, `baseline`, `baseline_requires_confirmation`, `profile_policy`, `persona_policy_rules`, `baseline_max_calls_per_turn`, and `calls_this_turn`. Return a frozen `WorkspaceToolDecision` with `disposition` (`allow`, `ask`, `deny`, `conditional`), `max_calls_per_turn`, and `requires_confirmation`.
- [x] A baseline denial stays denied. Preserve mandatory confirmation even when the posture is conditional. The future authenticated caller must provide the full server-resolved alias group, not request headers or the invoked spelling alone. Count actual dispatches across all aliases of that canonical tool within the current turn. Combine only caps with that same scope. A malformed document or rule denies. Compare a known count without incrementing it.
- [x] The complete evaluator file and four focused Persona Live tests passed (59 cases, six warnings). Review regressions preserve conditional confirmation, deny incomplete stored rows, cover alias-only rules, and keep the MCP name grammar off valid skill selectors. No Workspace dispatch coverage is claimed.

## Stage 3: Verify And Review

**Status:** Complete for this evaluator slice

- [x] Ruff, formatting, focused MyPy, and bytecode-free compilation passed. Raw Bandit on both touched Python files reported 37 test-only B101 assertions, no production findings, and no scan errors.
- [x] Docs/Backlog passed 229 checks on the reviewed update. Configured pre-commit hooks passed.
- [x] Independent review and re-review covered fallback, malformed input, alias and cap precedence, and side effects. Results are recorded in TASK-13246. Owner-aware lookup, preview, activation, provisioning, and Research adoption remain open.

### Saved Selector Compatibility (2026-12-10)

Normalize saved MCP selectors before validating their grammar, matching the existing Persona rule lookup. The exact and prefix regressions reproduced overbroad denial before the fix; the named tool still denied in both cases. The verification run on dev `dce61a70cb` recorded 123 passes, including all 59 evaluator cases and four Persona Live cases. Two Docs refresh failures reproduced against the same Researcher and Evaluations mirrors on untouched dev. Ruff and bytecode-free compilation passed, and raw Bandit reported only 38 test assertions. Independent re-review found no blocking issue. Nothing in this slice enables preview, binding writes, or dispatch.
