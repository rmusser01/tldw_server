# Chat Fallback Deduplication Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans or subagent-driven-development. The stages below track verification.

**Goal:** Deduplicate the synchronous request preparation and fallback selection used by the Chat completion executors.

**Architecture:** A single Chat request-preparation helper runs structured negotiation, tool eligibility, and prompt-cost evaluation. A fallback selection helper and a fallback structured-preparation helper serve non-streaming, direct streaming, and the streaming queue worker. The helpers live next to the existing structured and prompt-cost functions in `chat_service.py` so the existing patch sites continue to work.

**Tech Stack:** Python, asyncio, pytest, and the existing Chat execution stages.

**Spec:** TASK-13950.182 and the approved provider-execution design review. Started at `origin/dev` commit `2053ec5ad4`, then rebased onto `6ced097df2` before publishing.

**ADR check:** No new ADR. The refactor preserves gateway dispatch (ADR-025), usage ownership (ADR-067), and user-owned-key accounting (ADR-083).

## Stage 1: Baseline and Regression Coverage

**Status:** Complete

- [x] Run the golden suite and the six affected fallback, guardrail, tool, and structured-event suites on current dev. Baseline: 591 passed.
- [x] In `test_chat_service_fallback.py`, exercise shared provider selection with an enabled certified failure and disabled, uncertified, and client-failure variants. Assert that only certified eligible failures consult the manager and exclude the failed provider.
- [x] In that file, exercise shared fallback structured preparation with a previously negotiated JSON schema and both fallback provider format capabilities. Assert that negotiation carries the original schema forward and applies the returned format to the fallback arguments.
- [x] In `test_chat_service_streaming_tool_autoexec.py`, pin fallback guard order. A failed tool-mode check follows one cost check for direct streams and precedes any cost check for queued streams.
- [x] Run the new contract tests against the base. The shared-helper cases failed because there was no common contract. Both guard-order assertions passed.
- [x] Address review coverage by exercising fallback schema negotiation through all three executor paths using the real streaming queue. Test simultaneous cost and tool rejection for non-stream fallback. Verify that both shared helpers preserve catch-time lookup of the recognized structured error classes.

## Stage 2: Share Synchronous Preparation and Selection

**Status:** Complete

- [x] Implement `_prepare_chat_request(cst, *, streaming: bool) -> PromptCostGuardrailDecision | None` in `chat_service.py`. Resolve an absent structured context, apply it, check tool eligibility, then evaluate the prompt budget. Return the decision for non-stream response metadata, preserving the existing structured error conversion.
- [x] Implement `_prepare_chat_fallback_request(cst, provider: str, args: Any) -> None`. Check that refreshed args contain `messages_payload`, negotiate with the original requested format when available, and apply the negotiated format. Keep the application call outside the structured negotiation handler as in the current fallback sites.
- [x] Implement `_select_chat_fallback_provider(cst, error: Exception) -> str | None`. Preserve the current enablement, client-error and replay checks and exclude the failed provider from the selection. Call it after current failure accounting on all three fallback paths.
- [x] Replace the duplicate synchronous blocks in `completion_pipeline.py` and `streaming_pipeline.py`. Keep each mode's refresh/dispatch awaits, handlers, guard order, time budget, callback timing, and protocol-specific result mapping in its caller.
- [x] Run the new contract tests and the focused baseline suite. 603 tests passed. The golden reference file has the same Git blob ID as dev.

## Stage 3: Integration Verification

**Status:** Complete

- [x] Run the executor structure and workflow contract checks. The related gateway, structure, and workflow tests passed (327 tests); the final structure and size checks passed (35 tests).
- [x] Run the local `chat-executors` selection. Result: 1 failed, 1426 passed, 63 skipped. The PostgreSQL fixtures skipped because no database was available. The failing run-first rollout test returned HTTP 503 (`missing_provider_credentials`) before entering the executor; the same test reproduced the same failure on untouched `origin/dev` at `2053ec5ad4`.
- [x] Review the changes and verify error boundaries, fallback order, and usage settlement. The follow-up review found no remaining issues. Compilation and Bandit passed. Ruff reported no new diagnostics compared with dev.
- [x] Record local results in TASK-13950.182. Record supersession of TASK-13950.25.1 alongside the follow-up while retaining the original design on its branch.
- [x] Re-run the 603 focused tests on the updated base. All passed. Fix the rollout integration test to provide fake credentials through the request runtime's config snapshot; the original test failed with HTTP 503 and passed with this fixture change.
- [x] Verify `chat-executors` with PostgreSQL before closing TASK-13950.182. [The diagnostic job](https://github.com/rmusser01/tldw_server/actions/runs/46186050099/job/141107802780) passed on `ce68f296dc`: 1490 passed, 3 deselected by the existing workflow, 0 skipped. The golden reference is unchanged. Per ADR-106 this is a diagnostic result, separate from the checks on [PR #3691](https://github.com/rmusser01/tldw_server/pull/3691).
