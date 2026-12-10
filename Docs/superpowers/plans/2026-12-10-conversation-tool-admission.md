# Unmounted Conversation Tool Disables Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Implement and prove deny-only projection for a frozen, scope-bound conversation preference without mounting a caller.

**Architecture:** Reuse the existing conversation scope, published native tool revisions, and current Workspace decisions. Keep the result pure and isolated in one module.

**Tech Stack:** Python 3.12, frozen dataclasses and pytest.

**Spec:** [Unmounted conversation tool disables](../../Design/2026-12-10-conversation-tool-admission.md)

## Global Constraints

TASK-13246 only. No schema, persistence, public API, settings changes, preview mounting, binding writes, approvals, quota consumption or dispatch. Neither a captured preference nor an empty result can broaden a decision. No new ADR; proposed ADR-121 is unchanged.

## Review Focus

- Absence, corrupt data and unavailable reads cannot share the same outcome.
- Equal values with different owners, incarnations or revisions cannot validate a stale capture.
- Replacing a published definition with identical content must invalidate the prior token.
- Unknown input names cannot bypass a matching disable. Live revocation and caps keep their authority.
- A caller cannot turn an explicit empty result into fallback discovery.

### Task 1: Pure capture and projection

**Files:** `tldw_Server_API/app/core/Workspaces/conversation_tool_admission.py` and `tldw_Server_API/tests/Persona/test_conversation_tool_admission.py`. Use the existing directory-wide Persona policy shard; the Workspace shard enumerates files.

**Interfaces:** `ConversationToolDisableRead(scope, revision, disabled_names)` contains one trusted typed observation. `capture_conversation_tool_disables(scope=..., observed=..., current=..., observed_definitions=..., current_definitions=...)` returns `CapturedConversationToolDisables | None`. That capture's `project(scope=..., definitions=..., decisions=...)` returns a narrowed decision dictionary, possibly empty, or `None` on refusal. None read/definition/decision inputs indicate unavailability.

- [x] Add a focused red test for the missing deny-only contract. Then cover unavailable vs explicitly empty, exact scope/revision and definition matches, unknown names, frozen same-turn preferences and latest policy decisions.
- [x] Implement the pure helper using the already-published revision and disposition types. Confirm nonempty and empty decisions preserve the existing confirmation/cap posture; use no application or database path.
- [x] Verify the full new suite and existing Persona policy evaluator, lint, bytecode-free compilation, raw touched Python Bandit, Doc and Backlog guards. Request independent Superpowers review.
- [x] Record exact results in [TASK-13246](../../../backlog/tasks/task-13246%20-%20Define-and-implement-Workspace-Persona-tool-profile-parity.md). Keep the commit local; do not change or arm #4453.

Superpowers re-review confirmed the malformed-scope ordering regression and independent-read and conditional-posture coverage were addressed. The next slice still needs a separately designed preference reader and proof that it cannot reuse a revision after reset; this plan does not mount or activate any caller.
