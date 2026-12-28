# Workflow Step Adapters Surface Provider Configuration Failures: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fail the step when the model provider's key is missing or rejected, instead of returning fallback output, in the step adapters that call the chat API directly and already let the quota and moderation refusals through. The run then shows `provider_credential_error` and "Open provider keys" (#5842 and #5861). The HTTP endpoints that reuse these adapters keep their responses.

**Architecture:**
- One shared tuple, `STEP_FAILING_LLM_ERRORS`, in `Workflows/adapters/_common.py`. It replaces the `(LLMQuotaExceededError, LLMPolicyRefusal)` re-raise at 18 sites:
  - 17 leaf adapters: 9 content-generation adapters, every one except Notes Studio generate (Decision 5), 4 nlp, 2 bibliography, image describe and translate;
  - messaging's character chat.
- It also replaces the parallel adapter's quota re-raise, and adds a clause to `subtitle_translate`, which wraps translate.
- Every `ChatConfigurationError` re-raises, not just the credential ones (Decision 1).
- The three non-workflow callers map the new raise back to the response they give today (Decision 5).
- The engine already turns the raised exception into the reason code (#5842's `failures.normalize_reason_code`), so nothing changes in the engine.

**Tech Stack:** Python 3, pytest (asyncio), `unittest.mock`.

**Spec:** `backlog/tasks/task-16535.29 - Workflows-step-adapters-that-swallow-provider-credential-failures.md`, which is on `chore/workflow-editor-quick-wins-closeout` (#5920). Its AC #1 says "credential ChatConfigurationError"; Decision 1 widens that, and the task's AC is amended to match at close-out.

## Decisions

1. **Re-raise every `ChatConfigurationError`, not only credential ones.**
   - The other codes say the step can't run as configured, too:
     - `provider_disabled` and `model_denied` are admin refusals, and so is `model_not_allowed`, which only refuses the server key (`usage_accounting.py:367-370`).
     - `provider_model_inventory_unavailable` and `credential_store_unavailable` are outages.
     - A step with no provider or model set: the gateway raises "LLM provider is required.", "Model is required for provider." or "LLM adapter unavailable." (`gateway.py:862`, `:900`, `:1472`). These steps never produced real output; they now fail instead of returning fallback output. Every adapter except translate (which defaults to `openai`) passes a blank provider through. Pinned by `test_a_step_with_no_provider_fails`.
   - Today each of them returns fallback output that looks like a success. After this change they fail the step with `runtime_error`, which is retryable but has no provider-keys action.
     - An outage now fails on the first attempt unless the step sets `retry`. translate's default retry is 0 (`engine.py:1919`).
     - An admin refusal is retried if the step sets `retry`, and fails again each time.
     - Giving these their own reason codes is a follow-up, not part of this plan.
   - A credential-only predicate would need a second `except` clause at each of the 20 sites to save these cases from failing.
   - Transient provider failures (`ChatProviderError`, `ChatRateLimitError`, `ChatBadRequestError`, network errors) keep their fallback. Pin that with the Review Focus #2 test.
2. **Summarize and evaluations are out of scope.** Both go through a library that rewraps the provider error before the adapter sees it:
   - **Summarize** calls `Summarization_General_Lib.analyze`, which returns `"Error: …"` strings by default. With `raise_on_error=True` it raises `SummaryProviderError`, whose taxonomy folds a missing key ("<Provider> API Key required.", a `provider_configuration_invalid` `ChatConfigurationError`) into `configuration`, together with blocked endpoints and disabled providers.
   - **Evaluations:** G-Eval turns a missing key into a plain `ChatAPIError(502)` (`ms_g_eval.py:212`, `:618`; `unified_evaluation_service.py:789-790`).
   - Close-out files both as TASK-16535.30.
3. **The parallel adapter uses the same tuple.**
   - Today, without `fail_fast`, a sub-step's moderation refusal (`LLMPolicyRefusal`) becomes `{"error": "parallel_step_error"}`. Only the quota error escapes. After this change a refusal or a configuration failure also fails the parallel step, as it does in every other step.
   - This is a behaviour change for the moderation refusal, and a test pins it.
4. **Landing.**
   - If #5842 is still open, fold this into it as a fast-forward from its head (3edec8cbe6 at planning time). It keeps #5842's queue place.
   - If #5842 has merged, open a new PR to `dev` from the same commits rebased onto `dev`.
5. **The HTTP callers keep their responses.** Three adapters also serve non-workflow callers:
   - **The flashcard generate endpoint** (`flashcards.py:2698`) and **the study-suggestion follow-up action** (`study_suggestions.py:440`) call `run_flashcard_generate_adapter`. Today a provider configuration error there becomes 400 `flashcard_generate_error`, which `tests/Flashcards/test_flashcard_pair_transport_contract.py:256-273` and `:322-328` pin.
     - Each call gets its own inner `try` around just the adapter call (`flashcards.py:2698-2710`, `study_suggestions.py:440-451`), with `except (ChatAuthenticationError, ChatConfigurationError): raise HTTPException(status_code=400, detail="flashcard_generate_error") from None`.
     - Don't put the clause on the outer `try` (`flashcards.py:2765`): it would also catch claim-verification errors (`:2735`) and label them wrongly.
     - `study_suggestions.py` must import both exception classes.
     - The endpoint's test-mode branch only matches raw provider text, never `flashcard_generate_error`, so nothing changes there.
   - **Notes Studio generate** returns a labelled `deterministic_fallback` payload on any error, and Notes Studio relies on it (`studio_service.py:193`). Its adapter site keeps the old `(LLMQuotaExceededError, LLMPolicyRefusal)` tuple, so a workflow step of that type still falls back.
   - **Notes Studio diagram** (`studio_service.py:489`) raises `InputError("Notes Studio diagram generation returned no accepted diagram.")` when the adapter returns an error. The `await self.diagram_adapter(...)` call there maps `(ChatAuthenticationError, ChatConfigurationError)` to that same `InputError`, with `from None`. The mapping goes at the call, not in the shim `_run_diagram_generate_adapter`, so injected adapters get it too: production builds the service without adapters (`notes.py:6257`), but tests inject their own.

## Global Constraints

- Exact name and home: `STEP_FAILING_LLM_ERRORS: tuple[type[BaseException], ...] = (LLMQuotaExceededError, LLMPolicyRefusal, ChatAuthenticationError, ChatConfigurationError)` in `tldw_Server_API/app/core/Workflows/adapters/_common.py`, importing the four classes from `tldw_Server_API.app.core.exceptions`.
- Every site keeps its existing comment and its position before the fallback `except`. The clause becomes `except STEP_FAILING_LLM_ERRORS:` followed by `raise`.
- `run_notes_studio_generate_adapter` (`generation.py:893`) and `evaluation/eval.py` keep their current clauses.
- No engine, `failures.py`, provider or schema changes. The only changes outside `Workflows/adapters` are the three Decision 5 call sites.
- Tests mock the chat call, as `test_adapters_llm_quota_refusal.py` does. No network: patch `perform_chat_api_call_async` on the adapter module, or `CHAT_CALL`, exactly as the quota tests do for the same adapter.
- Python: `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python`. Run pytest with `-p no:cacheprovider --basetemp=$TMPDIR/<name>`, and delete the basetemp afterwards.
- Every commit ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never use `--no-verify`.

## Review Focus

1. **A nested `try`, or a wrapping adapter, swallows the error before it reaches the engine.** The step must still fail. The parametrized tests over all 17 leaf adapters cover the nested case (Task 1), and the `subtitle_translate` test covers the one wrapper (Task 2). If a case fails, apply the tuple there too.
2. **A transient provider failure (`ChatProviderError`) must keep the fallback.** For example, translate still returns `fallback: True`. Test: `test_a_transient_provider_failure_keeps_the_fallback` (Task 1).
3. **A missing key in a parallel sub-step without `fail_fast` fails the parallel step**, rather than leaving an error entry. Test: `test_parallel_fails_on_a_provider_config_error_without_fail_fast` (Task 2).
4. **A moderation refusal in a parallel sub-step without `fail_fast` now fails the step** (Decision 3). Test: `test_parallel_fails_on_a_moderation_refusal_without_fail_fast` (Task 2).
5. **Through the engine, a translate step with no key fails on its first attempt**, even with `retry` set, with `reason_code_core` `provider_credential_error`, not a completed run with fallback text. Test: `test_translate_without_a_key_fails_the_run_with_the_credential_code` (Task 2).
6. **The HTTP callers' responses don't change.** Flashcard generate and the study-suggestion action still answer 400 `flashcard_generate_error`, Notes Studio generate still falls back, and Notes Studio diagram still raises its `InputError`. Tests: the two existing flashcard contract tests, `test_notes_studio_generate_keeps_its_fallback_on_a_provider_config_error` and `test_diagram_provider_config_error_is_an_input_error` (all in Task 1).

---

### Task 1: The shared tuple, the leaf adapters and their HTTP callers

The HTTP callers change in this task, so that every commit passes every existing test.

**Files:**
- Modify: `tldw_Server_API/app/core/Workflows/adapters/_common.py` (add the tuple).
- Modify, as in Decision 5:
  - `app/api/v1/endpoints/flashcards.py` (inner `try` around `:2698-2710`);
  - `app/api/v1/endpoints/study_suggestions.py` (inner `try` around `:440-451`, plus both imports);
  - `app/core/Notes/studio_service.py` (around the `await self.diagram_adapter(...)` call at `:489`).
- Modify, replacing each `except (LLMQuotaExceededError, LLMPolicyRefusal):` or `except (LLMPolicyRefusal, LLMQuotaExceededError):`:
  - `adapters/content/generation.py` (9 sites; not `run_notes_studio_generate_adapter`);
  - `adapters/text/nlp.py` (4);
  - `adapters/research/bibliography.py` (2);
  - `adapters/content/image.py` (1);
  - `adapters/llm/translate.py` (1);
  - `adapters/integration/messaging.py` (1).
- Drop each module's now-unused imports of `LLMQuotaExceededError` and `LLMPolicyRefusal`. Keep any import that is still used elsewhere in the file.
- Test:
  - `tldw_Server_API/tests/Workflows/adapters/test_adapters_llm_quota_refusal.py`;
  - `tldw_Server_API/tests/Notes_NEW/unit/test_notes_studio_service.py` (the diagram case).

**Interfaces:**
- Produces: `STEP_FAILING_LLM_ERRORS` in `Workflows/adapters/_common.py`, as in the Global Constraints. Task 2 imports it.

- [ ] **Step 1: Write the failing tests.** Add them to `test_adapters_llm_quota_refusal.py`.
  - Hoist the existing adapter lists into module constants, `GENERATION_ADAPTERS` and `TEXT_AND_RESEARCH_CASES`, and reuse them in the existing tests unchanged.
  - Add:

```python
def _config_errors() -> list[Exception]:
    return [
        ChatAuthenticationError(provider="openai", message="The provider rejected the credential while listing its models."),
        ChatConfigurationError(provider="openai", message="OpenAI API Key required."),
        ChatConfigurationError(message="Model is denied by the administrator.", error_code="model_denied"),
    ]

CONFIG_ERRORS = pytest.mark.parametrize("error", _config_errors(), ids=["rejected-key", "missing-key", "denied-model"])

# test_content_generation_fails_on_a_provider_config_error(adapter_name, error): over GENERATION_ADAPTERS minus
#   "run_notes_studio_generate_adapter",
#   patch.object(generation, "perform_chat_api_call_async", AsyncMock(side_effect=error));
#   pytest.raises(type(error)) around the adapter call.
# test_text_and_research_steps_fail_on_a_provider_config_error(adapter, config, error): over TEXT_AND_RESEARCH_CASES, patch(CHAT_CALL, ...).
# test_image_describe_fails_on_a_provider_config_error(error)
# test_translate_fails_on_a_provider_config_error(error): with is_test_mode patched False, as the existing translate test does.
# test_character_chat_fails_on_a_provider_config_error(error): drive messaging's character-chat path the way
#   test_integration_adapters.py::test_character_chat_adapter_refused_answer_fails_the_step_and_is_not_saved drives it;
#   assert pytest.raises(type(error)) and that no assistant turn is saved.

# test_notes_studio_generate_keeps_its_fallback_on_a_provider_config_error(error): the same patch; assert the
#   result's "source" == "deterministic_fallback" and no exception.

@pytest.mark.asyncio
async def test_a_transient_provider_failure_keeps_the_fallback() -> None:
    with patch.object(translate, "is_test_mode", return_value=False), patch(
        CHAT_CALL, AsyncMock(side_effect=ChatProviderError(provider="openai", message="upstream 502"))
    ):
        out = await translate.run_translate_adapter({"input": "Bonjour", "target_lang": "en"}, {})
    assert out["fallback"] is True
```

  - Add `test_diagram_provider_config_error_is_an_input_error` to `test_notes_studio_service.py`, next to `test_rejected_adapter_result_retains_the_last_good_diagram` (`:1855-1870`), and build it the same way. The injected `diagram_adapter` raises `ChatConfigurationError(provider="openai", message="OpenAI API Key required.")`. Assert that the diagram request raises `InputError` and that the last good diagram is kept, as the neighbouring test asserts.
- [ ] **Step 2: Run the new tests and confirm they fail.**
  - Run: `.venv/bin/python -m pytest tldw_Server_API/tests/Workflows/adapters/test_adapters_llm_quota_refusal.py tldw_Server_API/tests/Notes_NEW/unit/test_notes_studio_service.py -q -p no:cacheprovider --basetemp=$TMPDIR/t1`
  - Expected FAIL:
    - every new `*_fails_on_a_provider_config_error` case ("DID NOT RAISE");
    - the diagram case (raises `ChatConfigurationError`, not `InputError`).
  - Expected PASS: the existing tests, `test_a_transient_provider_failure_keeps_the_fallback` and the Notes Studio fallback test.
- [ ] **Step 3: Add `STEP_FAILING_LLM_ERRORS` to `_common.py`, replace the 18 clauses, and make the three Decision 5 caller changes.** No other changes.
- [ ] **Step 4: Run the two files again.** Expected: all pass.
  - Then run `tldw_Server_API/tests/Workflows/adapters`, `tests/Flashcards`, `tests/StudySuggestions` and `tests/Notes_NEW` with `-n 4`.
  - Compare any failure with the same test at 3edec8cbe6 before calling it unrelated.
  - The two flashcard contract tests (`test_flashcard_pair_transport_contract.py:256-273`, `:322-328`) must pass.
- [ ] **Step 5: Commit.** `fix(workflows): step adapters fail on a provider configuration error instead of returning fallback output; flashcard and Notes Studio callers keep their responses (TASK-16535.29)`

### Task 2: Parallel, subtitles and the engine path

**Files:**
- Modify: `adapters/control/flow.py`. The parallel sub-step's `except LLMQuotaExceededError:` becomes `except STEP_FAILING_LLM_ERRORS:`, with its comment updated to name the configuration and moderation failures too.
- Modify: `adapters/video/subtitles.py`. Before the `except Exception` that wraps the `run_translate_adapter` call (about `:207`), add `except STEP_FAILING_LLM_ERRORS: raise`.
- Drop flow.py's import of `LLMQuotaExceededError` if nothing else uses it.
- Modify: `CHANGELOG.md`: one line at the top of `[Unreleased]` → `### Fixed`:
  `- **Workflow steps fail when the model provider's key is missing or rejected.** Translate, subtitle translate, image describe, the text, research and content-generation steps, character chat and parallel steps used to return fallback output that looked like success; they now fail with the credential reason code, so the run offers the provider-keys fix. A disabled provider, a denied model or a provider configuration outage also fails the step now, with a generic reason code. Summarize, evaluations and Notes Studio generate are unchanged, and so are the flashcard, study-suggestion and Notes Studio endpoints (TASK-16535.29).`
- Test:
  - `test_adapters_llm_quota_refusal.py` (parallel cases);
  - `tldw_Server_API/tests/Workflows/adapters/test_video_adapters.py` (subtitle case);
  - `tldw_Server_API/tests/Workflows/test_failure_reason_codes.py` (engine case).

**Interfaces:**
- Consumes: `STEP_FAILING_LLM_ERRORS` from Task 1.

- [ ] **Step 1: Write the failing tests.**
  - `test_parallel_fails_on_a_provider_config_error_without_fail_fast(error)` (`CONFIG_ERRORS`): copy `test_parallel_does_not_drop_a_refused_step`, with a sub-step that raises `error`. Assert `pytest.raises(type(error))`.
  - `test_parallel_fails_on_a_moderation_refusal_without_fail_fast`: the same, with the sub-step raising `LLMPolicyRefusal(...)`. Build it the way `test_engine_retry_classifier.py` does.
  - `test_subtitle_translate_fails_on_a_provider_config_error` in `test_video_adapters.py`, inside `TestSubtitleTranslateAdapter` next to `:1249`, using that file's local fixtures (`:71`, `:91`, `:113`).
    - Parametrize it over the same three errors. The fixtures are local, so define the list there rather than importing `CONFIG_ERRORS`.
    - Patch `translate.is_test_mode` to False and `CHAT_CALL` to raise the error.
    - Assert `pytest.raises(type(error))`.
  - `test_translate_without_a_key_fails_the_run_with_the_credential_code` in `test_failure_reason_codes.py`. Follow `test_investigation_reports_credential_code` there:
    - Use a one-step translate workflow with `"retry": 2` on the step.
    - Patch `CHAT_CALL` (`tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call_async`), not `translate`'s module attribute, which doesn't exist, to raise `ChatConfigurationError(provider="openai", message="OpenAI API Key required.")`. Patch `is_test_mode` False.
    - Read the step with `db.get_latest_step_run`, and the attempts from the run investigation, as `test_failure_reason_codes.py:181` does.
    - Assert:
      - the run status is `failed`;
      - `reason_code_core == "provider_credential_error"`;
      - `retryable is False`;
      - exactly one attempt despite `retry: 2`: the `CHAT_CALL` mock's `await_count == 1` and the investigation's `attempts` length is 1;
      - no step output with `fallback`.
- [ ] **Step 2: Run them and confirm they fail.** Expected:
  - the parallel cases return an error entry instead of raising;
  - the subtitle case returns `subtitle_translate_error`;
  - the engine case already passes on Task 1's base. Record that, and keep it as the end-to-end pin.
- [ ] **Step 3: Make the changes above and add the CHANGELOG line.**
- [ ] **Step 4: Run the gate under `zsh ~/.cache/claude-tools/disk_guard.zsh $TMPDIR/bt-wf -- … -n 4`.**
  - Directories: `tldw_Server_API/tests/Workflows`, `tests/Flashcards`, `tests/StudySuggestions`, `tests/Notes_NEW` and `tests/Moderation/surfaces`.
  - Compare every failure with the same test at 3edec8cbe6. The known ones are `test_evaluations_missing_action` and, under load, the websocket load benchmark.
- [ ] **Step 5: Commit.** `fix(workflows): parallel and subtitle steps fail on a provider configuration error (TASK-16535.29)`

### Task 3: Verify, review, land (controller)

- [ ] **Step 1: Whole-branch review** (opus, clean subagent) of `3edec8cbe6..HEAD`. Fix Critical and Important findings in one wave, then run a scoped re-review.
- [ ] **Step 2: Gates.**
  - `Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev`.
  - `Helper_Scripts/ci/test_quality_triage.py --enforce`: the changed test files must not be flagged.
  - Trial merge with `git merge-tree --write-tree` against `origin/dev`.
- [ ] **Step 3: Live check.** Run the backend from this head. Use a translate step and an `llm` step for OpenAI, each with `"model": "gpt-4o-mini"` set (without a model, `gateway.py:900` raises "Model is required for provider.", which is `runtime_error`), and no key. In the editor, with #5861's UI merged locally, the translate run fails with "Open provider keys", the same as the `llm` step. `POST /api/v1/flashcards/generate` with no key still answers 400 `flashcard_generate_error`.
- [ ] **Step 4: Land per Decision 4.**
  - Fold: push `HEAD:fix/workflows-retry-400-and-offloop-terminate` as a fast-forward. Check #5842 still shows its 2026-12-17T20:13:12Z arm time. Add the change, the evidence and Decision 1 to its body.
  - New PR: rebase onto `origin/dev`, open it to `dev` with the template sections and an ADR-004 Change summary waiver section, then arm it.
- [ ] **Step 5: Close-out** on `chore/workflow-editor-quick-wins-closeout` (#5920):
  - mark TASK-16535.29 Done, amending AC #1 to "every ChatConfigurationError" with Decision 1's reason;
  - amend AC #2 to match what proves it. The reason code depends only on the exception type, so a raise test per adapter plus the one engine test cover every family;
  - file TASK-16535.30, "Workflows: summarize and evaluations steps surface provider credential failures", with Decision 2's text. Note in it that Notes Studio generate keeps its fallback on purpose (Decision 5), and that admin refusals and outages get `runtime_error` (Decision 1);
  - run `check_backlog_task_ids.py`, then push.
