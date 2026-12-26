# Workflow follow-ups: build-time API key, credential reason code, run-results minors — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix three things found while shipping the run-results batch:
- the WebUI ignores a build-time API key on direct requests;
- provider credential failures have no reason code of their own (TASK-16535.27);
- the run-results review minors (TASK-16535.28).

**Architecture:** Three deliverables on three branches.
- **Part A (Task 1), a new PR from `origin/dev`.** It mirrors the env-key fallback, which the config service and the extension worker already apply, into `resolveDirectBrowserConfig`, the one reader every WebUI direct request uses.
- **Part B (Task 2), folded into #5842.** It gives `ChatAuthenticationError`, and a provider `ChatConfigurationError` about an API key, the reason code `provider_credential_error`.
  - Workflow LLM steps call `LLM_Calls/gateway.py:perform_chat_api_call_async` directly.
  - They don't opt into privacy-safe errors (no `call_policy`), and the chat endpoint's `_bound_provider_invocation_exception` is not on that path. So the exception class always arrives, and so does an adapter's own text.
- **Part C (Tasks 3–5), folded into #5861.** The editor switches from text matching to that code, and fixes the review minors.

**Tech Stack:**
- UI: React 18, antd 6, Zustand, zod, vitest with Testing Library (`apps/packages/ui`).
- Server: Python, FastAPI, pytest (`tldw_Server_API`).

**Spec:** the tasks and their acceptance criteria.
- **TASK-16535.27 and .28:** `backlog/tasks/task-16535.27 - *.md` and `task-16535.28 - *.md` on branch `chore/workflow-editor-quick-wins-closeout`. Read them with `git show origin/chore/workflow-editor-quick-wins-closeout:"backlog/tasks/<file>"`.
- **Part A:** there is no task file. Its spec is the root cause below.

## Root cause (Part A, settled by investigation on 2026-12-19)

- **Symptom.** The WebUI was built with `NEXT_PUBLIC_X_API_KEY`, and the browser stored `tldwConfig = {authMode:"single-user", serverUrl}` with no key, which the app's first load writes.
  - `GET /api/v1/workflows/step-types` gets a 401.
  - The Workflow Editor's "Open saved" is refused with "The server or authenticated account changed before the request was sent."
- **Why the editor looks connected.** `TldwConfigService.initialize` (`config-service.ts:440`) merges the build-time key (`getBuildTimeApiKey()`) into its in-memory config. The editor's owner snapshot comes from that config, so the editor shows as connected.
- **Why requests fail.**
  - Every WebUI direct request reads `resolveDirectBrowserConfig` (`services/tldw/direct-browser-config.ts`, used by `background-proxy.ts:438, 784, 1007`), which never merges the key.
  - Plain requests therefore go out keyless.
  - Scoped requests fail `servicePromptSingleUserApiKeyScopeMatches`, because the owner snapshot's scope came from the env key.
- **Working reference.** The extension worker already merges the key: `entries/background.ts:481-490`, `getEffectiveConfig`.
- **Intended invariant.** The test "hydrates %s identically for fenced client and worker reads" (`entries/__tests__/background.quick-ingest-authority.test.ts:180`) states that every reader merges the key the same way.
- **A second reader.** The scope lease's storage watcher, `storedConfigMatchesScope` (`services/service-prompts.ts:586-604`, wired at `:628`), compares the raw stored `tldwConfig` with the snapshot's key scope. A stored config with no key gives `"key:none"` (`chat-surface-scope.ts:105`), which never equals the env-key scope. So any `tldwConfig` write while the editor is open revokes its owner. That is found by review and not reproduced live; Task 1 pins it with a test.
- **Hypothesis confirmed live.** A temporary copy of the worker's rule in `resolveDirectBrowserConfig` made both requests succeed. It was reverted.

## Global Constraints

- **No new dependencies.** UI copy is plain-word sentence case, and uses theme tokens only. New visible text contains no raw codes such as `provider_credential_error`; the inspector's existing code badges (`WorkflowRunInspector.tsx:82-87`) stay as they are.
- **Git.**
  - Never use `git stash`, never `--no-verify`, never force-push, and never amend a pushed commit.
  - End every commit with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Never push from an implementer task; Task 6 pushes.
- **Branches.** Each task names its branch. Switch only with `git switch <branch>`, and check `git status --short` is empty first.
  - This plan file is untracked until Task 6, so it survives switches.
  - The `.superpowers/` workspace is git-ignored.
- **UI tests:** `cd apps/packages/ui && bunx vitest run <paths>`.
  - The editor set is `src/components/WorkflowEditor src/components/Common/Workflow src/store/__tests__ src/hooks/__tests__/useWorkflowEditorApi.test.ts src/services/__tests__/workflow-editor-definition.test.ts src/routes/__tests__/option-workflow-editor-shell.test.tsx`.
  - The full output must contain 0 "Maximum update depth".
  - Poll-dependent tests use real timers with `findBy*`/`waitFor({ timeout: 5000 })`; polls are 1.5 s apart.
  - To move past a time window, stub `Date.now` with `vi.spyOn(Date, "now")`. Never use fake timers in a `waitFor` test.
- **UI type check:** `cd apps/packages/ui && bun run typecheck`.
  - The baseline is 69 errors on `feat/workflow-editor-run-results`. Count the baseline yourself on another branch before your change.
  - Grep the output: none may be in changed files.
- **UI lint:** `cd apps && tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <files relative to apps/>`. Never use `bunx eslint`.
- **Server tests:** `zsh ~/.cache/claude-tools/disk_guard.zsh $TMPDIR/bt-wf -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest <paths> -q --basetemp=$TMPDIR/bt-wf`. The basetemp must be under `$TMPDIR`.
- **Test-quality ratchet (server):** `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python Helper_Scripts/ci/test_quality_triage.py --enforce` must pass. Fix the test; never raise the baseline.
- **Links:** use `SafeRouterLink` (`@/components/Option/ResearchWorkspace/SafeRouterLink`), as now.
- **ExecutionPanel stays lazy-loaded.**
- **Backlog:** edit only with backlog-py: `PYTHONPATH=tools/backlog-py/src /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m backlog_py --cwd . task …`

## Review Focus

1. **A stored config that has its own complete device or session credential.** The env key never replaces it, on the direct path or in the config service. Pinned in Task 1, test 2.
2. **True first run, with nothing stored.** The direct reader stays null, so the WebUI still shows "not configured", as the config service does. Pinned in Task 1, test 3.
3. **A refreshable OAuth credential error.** It stays retryable, so the workflow step's retry can refresh the credential. Pinned in Task 2.
4. **A webhook or search-provider "API key" failure.** The editor no longer offers the model provider-keys fix. Pinned in Task 3.
5. **Removed controls and focus.** When Approve, Reject or Retry removes the focused button, focus lands on the panel heading. When the action fails, focus stays on the button. Pinned in Task 4.

---

### Task 1: The WebUI sends the build-time API key on direct requests (Part A)

**Branch:** create `fix/webui-build-time-api-key` from `origin/dev`: `git fetch origin dev && git switch -c fix/webui-build-time-api-key origin/dev`.

**Files:**
- Modify: `apps/packages/ui/src/services/tldw/direct-browser-config.ts` (`resolveDirectBrowserConfig`, plus a new export)
- Modify: `apps/packages/ui/src/services/service-prompts.ts` (`storedConfigMatchesScope`)
- Create: `apps/packages/ui/src/services/__tests__/direct-browser-config.build-time-key.test.ts`. If test 5 needs a module mock that clashes with test 6, put test 5 in `config-service.build-time-key.test.ts` next to it.
- Modify: `CHANGELOG.md`, adding one line at the top of `[Unreleased]` → `### Fixed`
- Create (backlog): one top-level task, through backlog-py `task create` with no `--id`, so backlog-py assigns a free id.

**Interfaces:**
- Produces: `export const withBuildTimeApiKey = <T extends { authSource?: unknown; apiKey?: unknown }>(config: T | null): T | null` in `direct-browser-config.ts`.
  - It returns `{ ...config, apiKey: getBuildTimeApiKey() }` when all four of these hold:
    - the config is non-null;
    - `authSource !== "cookie-session"`;
    - it has no non-empty string `apiKey`;
    - `getQuickstartWebUiServerUrl()` returns no value. This mirrors `config-service.ts:322`, where `envApiKey` is null under quickstart.
  - Otherwise it returns `config` unchanged.
  - It uses `getBuildTimeApiKey` from `single-user-credential.ts` and `getQuickstartWebUiServerUrl` from `browser-networking.ts`.
- `resolveDirectBrowserConfig(storage)` returns `withBuildTimeApiKey(<the resolved config>)`.
- `storedConfigMatchesScope` applies `withBuildTimeApiKey` to the stored record before deriving its key scope. `service-prompts.ts` already imports `background-proxy`, which imports this file, so the import direction adds no cycle.

- [ ] **Step 1: Write the failing tests** in the new test file. Stub env with `vi.stubEnv`; for storage, follow the existing `background-proxy.*-scope.test.ts` tests.
  1. `uses the build-time key when the stored config has none`:
     - stored `{authMode:"single-user", serverUrl:"http://127.0.0.1:18800"}`, and `NEXT_PUBLIC_X_API_KEY=" env-key "`;
     - expect `(await resolveDirectBrowserConfig(storage))?.apiKey` to be `"env-key"`.
  2. `keeps a stored device key`:
     - the stored config holds a complete device credential: `credentialSource:"manual", apiKeyPersistence:"device", apiKeyServerOrigin:<serverUrl>, apiKey:"stored-key"`. Copy the fixture at `background-proxy.workflow-scope.test.ts:378-385`;
     - the env is set; expect `"stored-key"`.
     - A bare `apiKey` without those fields is scrubbed on read (`single-user-credential.ts:650-652`). The env key then applies, and the config service does the same (`tldw-api-client.quickstart-auth.test.ts:548`). Don't "fix" that.
  3. `stays unconfigured when nothing is stored`: no `tldwConfig` and the env is set. Expect `null`.
  4. `does not add the key in quickstart mode`:
     - stub `NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE="quickstart"` and whatever `getQuickstartWebUiServerUrl()` needs to return a URL (read it);
     - stored config without a key;
     - expect `apiKey` to be undefined.
  5. `agrees with the config service`:
     - `new TldwConfigService()` (exported at `config-service.ts:100`) initializes from the same area-aware Map storage mock and env;
     - its config `apiKey` equals the direct reader's, `"env-key"`;
     - do not mock `@/services/background-proxy` for this test.
  6. `a scoped request is sent with the key, not refused`:
     - through the real `bgRequest` on the WebUI direct path. Base it on `background-proxy.workflow-scope.test.ts:375-421` ("keeps the captured single-user key fence"), with the scope from `deriveSingleUserApiKeyCredentialScope("single-user", "env-key")`;
     - `fetch` is called once with header `X-API-Key: env-key`;
     - the call does not reject with the scope-changed error, which `createServicePromptScopeChangedError` builds with status 412.
  7. `a keyless tldwConfig write does not revoke an env-key owner` (in `service-prompts.test.ts`, or the new file):
     - env key set, and a lease bound to a single-user scope whose `expectedSingleUserApiKeyScope` comes from `"env-key"`;
     - a `tldwConfig` storage change with the same server and no key leaves `scopeInvalidatedSignal.aborted` false;
     - a change to a different stored device key still aborts it.
- [ ] **Step 2: Run the tests; tests 1, 5, 6 and 7 fail.** Run `cd apps/packages/ui && bunx vitest run src/services/__tests__/direct-browser-config.build-time-key.test.ts`.
- [ ] **Step 3: Implement the rule** described under Interfaces.
- [ ] **Step 4: Run the new file and the existing guards.** All must pass:
  - `src/services/__tests__/direct-browser-config.build-time-key.test.ts`;
  - `src/entries/__tests__/background.quick-ingest-authority.test.ts`;
  - `src/services/__tests__/tldw-api-client.quickstart-auth.test.ts`;
  - `src/components/Option/Settings/__tests__/tldw.disconnect-integration.test.tsx`;
  - every `src/services/__tests__/background-proxy.*.test.ts`;
  - `src/services/__tests__/service-prompts.test.ts`;
  - `src/services/__tests__/prompt-local-owner.*.test.ts`;
  - `src/services/__tests__/recipe-persistence-uncertainty.test.ts`.
  - These callers also read `resolveDirectBrowserConfig` and change behavior harmlessly: `useSettingsLoginStatus.ts:35`, `prompt-local-owner.ts:15`, `recipe-persistence-uncertainty.ts:248` and `tldw-frontend/lib/configured-auth-state.ts:14`. For example, the prompt owner goes from null to the env-key scope, which matches the worker.
- [ ] **Step 5: CHANGELOG line.** It goes at the top of `### Fixed`: `- **The WebUI uses a build-time API key on every request.** With \`NEXT_PUBLIC_X_API_KEY\` set and no key saved in the browser, requests went out without the key (401s), owner-scoped requests such as the Workflow Editor's "Open saved" were refused, and any settings write disconnected the editor's owner; the direct request path and the owner check now fall back to the build-time key the same way the connection settings and the extension do.`
- [ ] **Step 6: Run the type check and lint** on changed files, per the Global Constraints.
- [ ] **Step 7: Backlog task.**
  - `task create "WebUI: direct requests ignore the build-time API key" -s Done -l webui,auth,bug`.
  - The description gives the root cause in two sentences.
  - Add the AC "Direct requests and owner-scoped requests carry NEXT_PUBLIC_X_API_KEY when no key is stored". Then edit with `--check-ac 1`, check every DoD item, and add a final summary naming the test file.
  - Run `Helper_Scripts/ci/check_backlog_task_ids.py`.
- [ ] **Step 8: Commit.** Message: `fix(webui): direct requests use the build-time API key when none is stored`.

### Task 2: Provider credential failures get their own reason code (Part B, TASK-16535.27 server)

**Branch:** `git switch fix/workflows-retry-400-and-offloop-terminate`. Check `git rev-parse HEAD` equals `git rev-parse origin/fix/workflows-retry-400-and-offloop-terminate`.

**Files:**
- Modify: `tldw_Server_API/app/core/Workflows/failures.py`
- Modify: `tldw_Server_API/app/core/Workflows/investigation.py` (`_recommended_actions`)
- Test: `tldw_Server_API/tests/Workflows/test_failure_reason_codes.py`

**Interfaces:**
- Produces:
  - the module constant `PROVIDER_CREDENTIAL_REASON = "provider_credential_error"`;
  - envelope `category == "credential"`;
  - `retryable is False`, `retry_recommendation == "unsafe"`;
  - recommended action `"Add or update the model provider's API key, then run the workflow again."`
  - Task 3 relies on the code string `provider_credential_error` and the category `credential`.

- [ ] **Step 1: Write the failing tests** in `test_failure_reason_codes.py`.
  - `test_provider_auth_error_gets_credential_code`:
    - `normalize_reason_code(ChatAuthenticationError(provider="openai", message="The provider rejected the credential while listing its models."))` returns `"provider_credential_error"`;
    - `build_failure_envelope(<same>, step_type="llm")` has `category == "credential"`, `retryable is False` and `retry_recommendation == "unsafe"`.
  - `test_missing_provider_key_gets_credential_code`: `ChatConfigurationError(provider="mistral", message="Mistral API Key required.")` gives `"provider_credential_error"`, and so does `ChatConfigurationError(message="x", error_code="missing_provider_credentials")`.
  - `test_other_configuration_error_keeps_its_code`: `ChatConfigurationError(provider="x", message="LLM provider is required.")` does not give `provider_credential_error`.
  - `test_refreshable_oauth_auth_error_stays_retryable`:
    - a `ChatAuthenticationError` with `credential_refresh_retry_safe = True` set on it does not get the credential code;
    - and `is_retriable_reason(normalize_reason_code(err))` is True.
  - `test_credential_failure_recommends_adding_the_key`:
    - `_recommended_actions({"reason_code_core": "provider_credential_error", "retry_recommendation": "unsafe"}, [])`, imported from `investigation`, returns `["Add or update the model provider's API key, then run the workflow again."]`.
  - Integration, `async def test_investigation_reports_credential_code`. It keeps the source test's `prompt` step, since classification ignores step type:
    - copy `test_investigation_primary_failure_has_code_not_prose` in the same file, with one change: its stubbed adapter raises `ChatAuthenticationError(provider="openai", message="The provider rejected the credential while listing its models.")`. A stubbed adapter means no network call;
    - assert the run's investigation has `primary_failure["reason_code_core"] == "provider_credential_error"` and `primary_failure["category"] == "credential"`;
    - assert the investigation's recommended actions begin with the credential action.
- [ ] **Step 2: Run them; they fail.** Use the server test command on `tldw_Server_API/tests/Workflows/test_failure_reason_codes.py`.
- [ ] **Step 3: Implement.**
  - In `normalize_reason_code`, next to the `LLMPolicyRefusal` check:
    - a `tldw_Server_API.app.core.exceptions.ChatAuthenticationError` whose `getattr(error, "credential_refresh_retry_safe", None) is not True` returns `PROVIDER_CREDENTIAL_REASON`;
    - a `ChatConfigurationError` returns it too when `error.error_code == "missing_provider_credentials"`, or when its text matches `re.compile(r"\bapi[ _-]?key\b", re.I)`;
    - add `# ponytail:` on the regex: provider adapters raise "<Provider> API Key required." without setting `error_code`, and the workflow path keeps that text; the regex goes away once the adapters pass `error_code="missing_provider_credentials"`.
    - A provider 403 is also a `ChatAuthenticationError` (`exceptions.py:1031`), so it gets the code as well. That is accepted: a key without access to a model is fixed in the same place.
    - The import goes inside the function if a module-level one makes a cycle. Check with `python -c "import tldw_Server_API.app.core.Workflows.failures"`.
  - Add the code to `_NON_RETRIABLE_REASONS`. `_classify_category` returns `"credential"` for it.
  - `_recommended_actions` returns the action above when `reason_code_core == "provider_credential_error"`, before the recommendation branches. The artifacts line is still appended.
- [ ] **Step 4: Run the tests.** Run the file, then the whole of `tldw_Server_API/tests/Workflows`. Everything passes except the known `test_new_step_adapters.py::test_evaluations_missing_action`, which fails on plain `origin/dev`.
- [ ] **Step 5: Run the ratchet.** `test_quality_triage.py --enforce` must pass.
- [ ] **Step 6: Commit.** Message: `feat(workflows): provider credential failures get the provider_credential_error reason code (TASK-16535.27)`.

### Task 3: The editor uses the credential code (Part C, TASK-16535.27 UI)

**Branch:** `git switch feat/workflow-editor-run-results`. This branch is #5861's head.

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/failure-fixes.ts`
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (`failureFix`, `unsafeReason`, around line 212)
- Test: `__tests__/failure-fixes.test.ts` and `__tests__/WorkflowEditor.server-integration.test.tsx`

**Interfaces:**
- Consumes: from Task 2, `reason_code_core == "provider_credential_error"` and `category == "credential"`.
- Produces: `knownFailureFix(failure?: WorkflowFailureSummary | null): FailureFix | null`. `WorkflowFailureSummary` is the type of `primary_failure` in `types/workflow-editor.ts`.

- [ ] **Step 1: Rewrite the unit tests.**
  - `{reason_code_core:"provider_credential_error"}` returns the existing fix:
    - text "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.";
    - link "Open provider keys" to `/settings/provider-keys`.
  - `{reason_code_core:"runtime_error", error_summary:"The provider rejected the credential while listing its models."}` returns null.
  - `{reason_code_core:"runtime_error", error_summary:"Webhook API key invalid"}` returns null.
  - `null` returns null.
- [ ] **Step 2: Integration test** `the credential fix follows the server's code`:
  - the investigation's `primary_failure` has `{reason_code_core:"provider_credential_error", category:"credential", retry_recommendation:"unsafe", error_summary:"Mistral API Key required."}`;
  - the "Open provider keys" link is shown;
  - "Retry isn't offered: the model provider's API key needs fixing first." is shown.
  - Update any existing test that relied on the text match to send the code instead.
- [ ] **Step 3: Run them; they fail.**
- [ ] **Step 4: Implement.**
  - `knownFailureFix` keys on `reason_code_core` only. Delete the regex and its `ponytail:` comment.
  - ExecutionPanel calls `knownFailureFix(runInvestigation?.primary_failure)`.
  - `unsafeReason` gains `credential: "the model provider's API key needs fixing first."`.
- [ ] **Step 5: Run the editor set**, then the type check and lint.
- [ ] **Step 6: Commit.** Message: `feat(workflow-editor): the provider-keys fix follows the server's credential code (TASK-16535.27)`.

### Task 4: The approval card follows the step that feeds it, and focus survives removed controls (Part C, TASK-16535.28 AC1–2)

**Branch:** `feat/workflow-editor-run-results`.

**Files:**
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (`project`, around lines 247–261: `reviewed`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (the `Execution` heading, and `handleApprove`, `handleReject`, `handleRetry`)
- Test: `__tests__/WorkflowEditor.server-integration.test.tsx`

**Interfaces:**
- **The reviewed step.** The editor opens only linear definitions (`services/workflow-editor-definition.ts:90` refuses branches and other routing), so the definition step before the waiting one is the one that feeds it.
  - When the saved definition is loaded and the waiting step's index in `definition.definition.steps` is greater than 0, the feeding step is the definition step just before it.
  - `reviewed` is the step-run entry for that `step_id` with the latest `started_at`.
  - Otherwise, the definition is missing or failed, the step isn't found, or the feeding step has no entry: keep the current rule (the entry just before the waiting one, else "Run inputs").
- **Focus.**
  - The `Execution` `<h3>` gets `tabIndex={-1}`.
  - After Approve, Reject or Retry, once the button that was clicked is no longer in the document, focus moves to that heading.
  - If the button is still there, because the action failed or was cancelled, focus goes back to it when `document.activeElement` is `body`. A pending button is disabled, and Chrome drops focus from a disabled element.

- [ ] **Step 1: Write the failing tests.**
  - `the approval card reviews the step that feeds it, not a later side step`:
    - definition steps `[greet, review]`;
    - step runs in start order: `greet` (outputs `{message:"Hello Ada"}`), then `audit` (not in the definition, outputs `{message:"side"}`), then `review` (waiting_human);
    - the card shows `Output of "Log"` with "Hello Ada" and does not show "side". The shared fixture labels `greet` "Log" (`server-integration.test.tsx:283`).
  - `the approval card reviews the latest attempt of a re-run step`:
    - step runs `greet` (started 10:00:00, "Hello Bob"), `greet` (started 10:00:05, "Hello Ada"), `review` (waiting);
    - the card shows "Hello Ada".
  - `focus moves to the panel heading after %s removes the card`, as an `it.each` over Approve and Reject:
    - call `.focus()` on the button before clicking it, because `fireEvent.click` does not focus anything;
    - after the click (POST 200) and waiting for "Approval required" to disappear, `document.activeElement` is `screen.getByRole("heading", { name: "Execution" })`.
  - `focus returns to Approve when the approval fails`:
    - focus Approve, then click it; the POST rejects (500);
    - once the button is enabled again, the card stays and `document.activeElement` is the Approve button.
  - `focus moves to the panel heading after Retry`:
    - a safe retry is applied and "Retry failed step" disappears;
    - `document.activeElement` is the Execution heading.
- [ ] **Step 2: Run them; they fail.**
- [ ] **Step 3: Implement**, as described under Interfaces. The focus mechanism is the implementer's choice, for example a ref to the clicked button plus an effect that checks `isConnected`. It must not steal focus on any other render.
- [ ] **Step 4: Run the editor set**, then the type check and lint.
- [ ] **Step 5: Commit.** Message: `fix(workflow-editor): the approval card reviews the step that feeds it, and focus survives removed controls (TASK-16535.28)`.

### Task 5: Retry-watch expiry, owner revoke, fallback field, tighter tests (Part C, TASK-16535.28 AC3–6)

**Branch:** `feat/workflow-editor-run-results`.

**Files:**
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts`
  - the retry-watch skip in `refresh`, around lines 199–204;
  - `revoke`, around lines 95–107.
- Modify: `apps/packages/ui/src/components/WorkflowEditor/step-registry.ts`. Remove `promptMessage` from `wait_for_human.configSchema`.
- Modify: `apps/packages/ui/src/types/workflow-editor.ts:320`. Remove the config type's `promptMessage?`. Keep `HumanApprovalRequest.promptMessage` (`:466`), which `ExecutionPanel.tsx:400` and `useWorkflowEditorApi.ts:256` read.
- Test: `__tests__/WorkflowEditor.server-integration.test.tsx` and `__tests__/NodeConfigPanel.test.tsx`.

**Interfaces:**
- **Watch expiry.** When `refresh` reads the same failed run as the watch (same `runId`, `status === "failed"`, same `ended_at`) and `Date.now() >= watch.until`:
  - clear the watch;
  - call `showError("The retry didn't start, so the run is still failed. Check the failure below before trying again.")`;
  - then project as usual, so Retry is offered again.
- **Revoke.**
  - Call `setConnectionError("The authenticated workflow owner changed. Reopen the editor to reconnect.")` in place of `showError(…)`.
  - The connection notice, its settings link, the disabled reasons and the Save tooltip then all follow `connectionError`.

- [ ] **Step 1: Write the failing tests.**
  - `a retry the server never starts says so after the watch`:
    - the POST answers `applied`, and every later run read returns the same failed run;
    - after the first skipped read, advance `Date.now` by 16 s with `vi.spyOn(Date, "now")`;
    - the message above is shown, and "Retry failed step" is offered again.
  - Revoke: extend the existing owner-invalidation test (`server-integration.test.tsx:588`).
    - After the owner's scope is invalidated, the alert titled "Not connected to the tldw server" matches `/The authenticated workflow owner changed\. Reopen the editor to reconnect\./`. The span appends "Save and Run stay off until the editor connects." (`WorkflowEditor.tsx:642`).
    - Save's `aria-describedby` is `workflow-connection-notice`.
    - On hover, Save's tooltip does not contain "Connecting".
  - `NodeConfigPanel`, `Human Approval without a server schema shows one instructions field`:
    - `setupStore("wait_for_human", {})`, because a schema with no properties makes `resolveStepConfigFields` fall back to the registry's fields;
    - "Instructions for the reviewer" is shown, and "Approval Prompt" is not.
  - Cancel test (existing, conditional retry): after Cancel, wait for the dialog to close, then assert there were 0 retry POSTs.
  - `a not_found refusal does not re-read the run`:
    - the POST answers `not_found`;
    - "Retry refused: the run no longer exists." is shown;
    - no `GET /api/v1/workflows/runs/{id}` is made after the POST.
- [ ] **Step 2: Run them; the new ones fail.** The cancel and not_found tests are guards and may pass at once; say so in the report.
- [ ] **Step 3: Implement**, as described under Interfaces and Files.
- [ ] **Step 4: Run the editor set**, then the type check and lint.
- [ ] **Step 5: Commit.** Message: `fix(workflow-editor): say when a retry never started, show an owner change as a connection problem, drop the unused approval prompt field (TASK-16535.28)`.

### Task 6: Verify, review, land (controller)

- [ ] **Step 1: Whole-change reviews.** These are clean-subagent reviews (opus):
  - Part A: `origin/dev..fix/webui-build-time-api-key`;
  - Part B: `origin/fix/workflows-retry-400-and-offloop-terminate..fix/workflows-retry-400-and-offloop-terminate`;
  - Part C: `869968a333..feat/workflow-editor-run-results`.
  - Fix the Critical and Important findings in one wave per part, then run a scoped re-review.
- [ ] **Step 2: Gates.**
  - **Part A:**
    - its tests plus the existing auth guards (Task 1, Step 4);
    - the UI type check against its own baseline, and lint;
    - `run_local_ci.py --fast --base origin/dev --no-pytest`;
    - `apps/tldw-frontend/scripts/check-shared-hooks.mjs`.
  - **Part B:** the whole `tests/Workflows` directory, the ratchet, and `run_local_ci.py --fast --base origin/dev`.
  - **Part C:** the editor set, `__tests__/extension/entry-shell-performance.test.ts` (run from `apps/tldw-frontend`), both type checks, lint, local CI and shared hooks.
- [ ] **Step 3: Live checks** (Playwright, Chrome).
  - **Part A:** the web app built with `NEXT_PUBLIC_X_API_KEY` and nothing seeded.
    - Step types load, with no 401, and "Open saved" lists workflows.
    - With the editor open, saving any setting under Settings → tldw server does not disconnect it.
  - **Part B + C:** a backend from Part B's head, a web app from Part C's head, and the stored config seeded.
    - An `llm` step for OpenAI with no key shows "Open provider keys" and "Retry isn't offered: the model provider's API key needs fixing first.".
    - The inspector's recommended action reads "Add or update the model provider's API key, then run the workflow again.".
    - Approving moves focus to the Execution heading.
    - An approval that fails puts focus back on Approve. Force the failure by stopping the backend before you click.
- [ ] **Step 4: E2E.** Run `workflow-editor.spec.ts` and the Stage 4 axe check of the Workflow Editor, against Part B's backend and Part C's web app.
- [ ] **Step 5: Land.**
  1. **Trial merges** with `git merge-tree --write-tree`:
     - Part A against `origin/dev`;
     - Part B against `origin/dev`;
     - Part C against `origin/dev` and against Part B's head.
  2. **Part B:** push `fix/workflows-retry-400-and-offloop-terminate` as a fast-forward. Check #5842 is still armed at 2026-12-17T20:13:12Z, and add the change and its evidence to its body.
  3. **Part C:** commit this plan file, with its evidence appended, on `feat/workflow-editor-run-results`.
     - Push `feat/workflow-editor-run-results:fix/workflow-editor-palette-steps` as a fast-forward.
     - Check #5861 is still armed at 2026-12-18T05:59:17Z, and update its body.
  4. **Part A:** push the branch, then open a PR to `dev` with the repo's PR template sections.
     - ADR-004: ask the owner whether the waiver covers this PR, or for their Change summary, before arming it.
- [ ] **Step 6: Backlog close-out** on `chore/workflow-editor-quick-wins-closeout`:
  - mark TASK-16535.27 and .28 Done, with evidence;
  - run `check_backlog_task_ids.py`, then push.

## Execution evidence (2026-12-19)

The plan ran task by task: an implementer and a task review per task, then a whole-branch review (opus) per part, with one fix wave and a scoped re-review each.

**Commits**
- **Part A** (`fix/webui-build-time-api-key`, from dev dac3b68ba9): 66c8c14d41. It is one commit; the unpushed original 3cf27d8bf5 was amended to carry the new task id.
- **Part B** (on #5842's d1f578e24c): a4f6723890 (Task 2), then 3edec8cbe6 (its final-review fixes).
- **Part C** (on #5861's 869968a333):
  - 3a1fd29c4a (Task 3);
  - f6e7313b81 and 0aa0be1225 (Task 4 and its fix round);
  - e382a35a53 (Task 5);
  - 34d86dd1c8 (final-review fixes).

**Changes from the plan, with reasons**
- **Task ids.**
  - TASK-16549 and then TASK-16894 were already taken in open PRs (#5869, #5899).
  - Part A is TASK-16920, and its follow-up is TASK-16921. The web-clipper failure is TASK-16922, and the adapters that swallow credential failures are TASK-16535.29; both are filed in the close-out branch.
- **Task 2: no streaming-401 exemption.** The final review showed that the OpenAI adapter flags every streaming 401 (`openai_adapter.py:341-345`, via `base.py:152-153`). Workflows bind no refreshable credential, so a flagged `ChatAuthenticationError` gets `provider_credential_error` too, and its test asserts that. This departs from Review Focus #3, which assumed a refresh path that doesn't exist.
- **Task 4: when focus moves.** Focus moves to the Execution heading only when it is on the body, or still on the element that had it when the action started. It is checked after the Retry confirm closes. That way, a user who moved focus during the action keeps it. A confirmed Retry that settles during the dialog's close animation still moves focus (fix round 1).
- **Task 4: first step.** A waiting first step shows "Run inputs".
- **Task 5: watch timing.** The 15 s watch starts when the retry POST returns accepted, not when it is sent. A slow POST used up the window (final review). The new test "a slow retry POST does not use up the watch window" fails against e382a35a53.
- **Task 5: message wording.** "The retry didn't start, so the run is still failed. Check the failure before trying again." The first draft pointed "below", at nothing.
- **Step 3 (B+C): forcing the failed approval.** The approve POST was answered with a 500 from the browser's network route, not by stopping the backend. Stopping it would also stop the run the check needs.
- **Live checks used a local trial merge** of Part C and Part B (deleted afterwards), because Part C's UI needs Part B's code.

**Step 2: gates**
- **Part A, at 66c8c14d41:**
  - new tests 7/7;
  - auth guard list 593/594, with the one failure (web-clipper scope) identical on dev;
  - `service-prompts.test.ts` 92/92;
  - `background.quick-ingest-authority` 47/47;
  - type checks: UI 69, its known baseline; tldw-frontend 0;
  - lint clean, shared hooks 0 failures, backlog ids clean, local CI passed.
- **Part B, at 3edec8cbe6:**
  - `test_failure_reason_codes.py` plus its neighbour, 35 passed;
  - the whole `tests/Workflows` directory: 2625 passed, 6 skipped, 2 failed. Neither failure comes from this change. `test_evaluations_missing_action` fails the same way with Part B's files reverted. The websocket load benchmark is load-dependent, and the machine was at a load average of about 90;
  - local CI passed: compileall, ruff, mypy, repo guards and bandit;
  - the ratchet's offenses are all in files this change doesn't touch.
- **Part C, at 34d86dd1c8:**
  - editor set: 98 files, 1018 passed, 0 "Maximum update depth";
  - `entry-shell-performance` 63/63;
  - type checks: UI 69, tldw-frontend 0;
  - lint clean, local CI passed, shared hooks 0 failures.

**Trial merges** (`git merge-tree`) were all clean: A with dev, B with dev, C with dev, and C with B.

**Step 3: live checks** (Playwright, headless Chrome)
- **Part A:** a web app built with `NEXT_PUBLIC_X_API_KEY`, with nothing stored in the browser.
  - Step types returned 200, with no 401 anywhere.
  - "Open saved" listed workflows, and `GET /api/v1/workflows` returned 200.
  - **Settings write, in a second tab:** adding a field to `tldwConfig` left the editor connected. "Open saved" still listed workflows, with `GET /api/v1/workflows` 200.
  - **Control:** writing a stored credential with a different key changed what the editor's next requests sent (401). So a write from another tab does reach the editor.
- **Part B + C:** the stored config was seeded.
  - An `llm` step for OpenAI with no key showed "Open provider keys" (`/settings/provider-keys`) and "Retry isn't offered: the model provider's API key needs fixing first.", with no Retry button.
  - The inspector showed `provider_credential_error`, `credential` and `unsafe`, with the action "Add or update the model provider's API key, then run the workflow again."
  - The approval card showed `Output of "Greet"`.
  - Approving from the keyboard put focus on the "Execution" heading.
  - When the approval was forced to fail, the card stayed and focus went back to Approve.
- **Not checked live:** focus after a confirmed Retry. No fixture fails with a `conditional` recommendation; the unit tests cover it.

**Step 4: e2e**, against the B + C trial merge: `workflow-editor.spec.ts` 9/9 and the Workflow Editor's Stage 4 axe check 1/1.
