# Chat Endpoint Dependency Cleanup Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans, test before changing a dependency, and verify each checkpoint.

**Goal:** Finish TASK-13950.215, then complete only the Chat-side work of TASK-13950.214.

**Architecture:** Keep the endpoint signature and execution ordering unchanged. Name the real owner of test patches and let Chat use-case modules call owned helpers directly. Keep only live endpoint overrides on the proxy; Persona is out of scope.

**Tech Stack:** FastAPI, pytest, AST structure pins, Ruff, Bandit, and backlog-py.

**ADR check:** No new ADR. This reduces the temporary endpoint compatibility surface described by TASK-13950.26 without changing provider, authorization, persistence, or public API rules. ADR-025 still governs provider dispatch; ADR-106 still governs CI tiering.

## Stage 1: Repair Prompt Template Tests

**Status:** Complete

- [x] In `tests/Chat/integration/test_chat_endpoint.py`, provide the synthetic frozen credential snapshot and assert that the structured-success case's loader mock was called. The endpoint mock failed with zero calls after the API returned 200.
- [x] Retarget active template mocks in that file, `test_chat_completions_integration.py`, and `test_chat_run_first_rollout.py` to the bindings read by `core/Chat/chat_service.py`. Remove the redundant mocks from the missing-key case and the endpoint's unused imports.
- [x] Tighten the Chat entry in the endpoint patch baseline from 206 to 195 non-monkeypatch sites. The seven focused endpoint cases and the run-first/non-external cases passed. The global patch ratchet reports the same 39 unrelated violations as the base, with zero introduced; live provider tests were not run.

## Stage 2: Pin Chat Call State and Dependencies

**Status:** Complete

- [x] Compare `_ChatCompletionDeps.NAMES` to use-case reads and the AST inventory of endpoint patches: 13 of 51 names are patched. Keep the saved-media and history-sync API adapters as explicit stage inputs instead of adding a core-to-API import.
- [x] Add guards that require every Chat proxy name to be used and patched, cap the Chat proxy, and require every copied request parameter to have a real state read. Do not tighten the Persona proxy in this change.

## Stage 3: Route Chat Calls to Their Owners

**Status:** Complete

- [x] Move endpoint-local Chat helpers to the owning core modules and keep API-only callbacks explicit. Reduce the proxy from 51 to 7 still-patched names. Tighten the Chat patch ceilings from 85/195 after TASK-13950.215 to 41/186. Move the measured environment-read and delegated DB call ceilings without increasing either total.
- [x] Remove the unread auth-header and routing-store slots from `ChatCompletionCall` without changing the endpoint's FastAPI dependency signature.

## Stage 4: Verify the Chat Slice

**Status:** Complete (Chat only)

- [x] Local executor run before rebase: 1,444 passed; 65 skipped because the PostgreSQL fixture could not connect; one live-stream test deselected by the workflow's selection.
- [x] On dev `6aa66903be`: 159 structure and boundary checks passed. The focused behavior run passed 304 cases; its two template fixture failures passed in the final full endpoint run (22 passed, 3 existing skips). The final rerun also repaired the other mocked OpenAI cases that still relied on the old credential lookup.
- [x] Whitespace and Python compilation checks passed, and Bandit found zero production findings. Unrelated repo-wide static guard failures and the invalid-JSON legacy retry failure were present on the base. TASK-13950.214 remains open for the Persona proxy.
