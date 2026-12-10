# Owner-Scoped Conversation Tool Preference Reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** Read an existing owned conversation preference and prove reset cannot reuse earlier revision evidence.

**Architecture:** One private, FK-backed revision slot in an unregistered schema, one committed ChaCha SELECT, and a typed adapter into the existing deny-only capture.

**Tech Stack:** Python 3.12, SQLite, PostgreSQL, pytest.

**Spec:** [Owner-scoped conversation tool preference reader](../../Design/2026-12-10-conversation-tool-preference-reader.md).

## Global Constraints

Keep the preview route unmounted. No Workspace binding writes or live dispatch; no preference writer, startup migration, or deployment operation. Install the schema only in disposable fixtures. Use the official PostgreSQL fixture, not an ambient or shared backend.

## Review Focus

- Empty, reset, repeated reset and re-created values must never validate an earlier witness.
- Old revision updates, slot deletion and SQLite replacement must not erase the revision fence.
- Foreign, moved, deleted and re-created parent scope must not read an old slot.
- Missing slots/guards and malformed JSON must refuse, not behave like verified absence.
- The reader uses a committed read, not the caller's writer or uncommitted data.

### Task 1: Read and prove revision freshness

**Files:** `tldw_Server_API/app/core/DB_Management/chacha/conversation_tool_preference_schema.py`, `tldw_Server_API/app/core/DB_Management/chacha/conversation_tool_preference_store.py`, `tldw_Server_API/app/core/Workspaces/conversation_tool_preference_reader.py`, `tldw_Server_API/tests/DB_Management/test_conversation_tool_preferences.py`. Extend the existing `chacha/context.py` committed reader to select an optional PostgreSQL SELECT only after it finds an already-ready backend.

**Interfaces:** `conversation_tool_preference_schema(*, postgres: bool)` returns fixed DDL statements (no invocation from production). `read_owned_conversation_tool_preference(ctx, *, scope)` returns a revision and raw payload, or `None`. `read_conversation_tool_disables(db, *, scope)` returns the existing immutable deny observation, or `None`.

- [x] Run a red test for the missing committed reader. Add reset, stale transition, scope, guard drift, corruption, and transaction tests on both engines.
- [x] Implement the private schema, committed owner-scoped SELECT and typed adapter. Apply the schema only to the official isolated test targets. The backend-refresh regression also went red before query selection was moved into the committed read.
- [x] Run isolated SQLite and required PostgreSQL tests; verify the previous admission and Persona policy suites, shard/Docs/Backlog guards, Ruff, compilation, and raw touched-scope Bandit. Independent Superpowers review and follow-up verified the SQLite key, parent guard, PostgreSQL policy and payload fixes.
- [x] Append verified evidence to [TASK-13246](../../../backlog/tasks/task-13246%20-%20Define-and-implement-Workspace-Persona-tool-profile-parity.md). Keep the commit local; do not change or arm #4453.

Final selected run: 149 passed, including all 41 preference-reader cases. Registration, first-slot provisioning, a trusted writer, purge-role and restore fencing, and any deployed admission are outside this slice.
