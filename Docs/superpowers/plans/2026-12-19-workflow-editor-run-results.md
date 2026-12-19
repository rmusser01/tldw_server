# Workflow Editor Run Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a person see and act on a run's results in `/workflow-editor`: each step's output and the run's result (TASK-16535.4), a correct elapsed time (.16), an approval card that shows the instructions and the data to review (.3), Retry for a failed run that is safe to retry (.6), and the UI half of .19 (rename cue, approver field, connection notice).

**Architecture:**
- All changes are in the WebUI (`apps/packages/ui`, plus one e2e page object). They read fields that #5842 adds to the Workflows API (step `outputs` and `outputs_truncated`, run `created_at`, `started_at` and `ended_at`). Every new field is optional, so the UI still works against a server without them.
- The branch starts at #5861's head (`origin/fix/workflow-editor-palette-steps`, 0a2a65c7ff) and is pushed into #5861 as a fast-forward (owner decision 2026-12-19), so it keeps #5861's queue place.
- #5842 is ahead of #5861 in the queue, so the API change lands first.

**Tech Stack:** React 18, TypeScript, Zustand, antd 6.2.1 (`@rc-component/tooltip` 1.4.0), zod, react-router-dom, vitest with Testing Library (`apps/packages/ui`), Playwright e2e (`apps/tldw-frontend`).

**Spec:**
- `Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md`.
- The acceptance criteria of TASK-16535.3, .4, .6, .16 and .19 in `backlog/tasks/`.
- Both arrive with #5856, which is queued. Until it merges, read them from `chore/workflow-editor-quick-wins-closeout` (local and on origin).

## Global Constraints

- **Merging:** these commits go into #5861 by a plain fast-forward push of `feat/workflow-editor-run-results` to `fix/workflow-editor-palette-steps`. Never force-push, never merge directly, never disarm.
- **Dependencies:** no new ones.
- **UI copy:** sentence case and plain words. No raw status codes or internal ids in visible text. Use the exact copy this plan gives.
- **Confirmations:** use `useConfirmDanger()` from `@/components/Common/confirm-danger`. Never use `window.confirm`.
- **Colours:** theme variables or existing Tailwind tokens only. No new hex values.
- **Strings:** hard-coded English, as in the rest of the editor.
- **Lazy panels:** `NodeConfigPanel` and `ExecutionPanel` stay lazy in `WorkflowEditor.tsx`. Never import them statically (`apps/tldw-frontend/__tests__/extension/entry-shell-performance.test.ts` forbids it).
- **Router:** the editor's tests render without a router. Every link uses the existing `SafeRouterLink` (`@/components/Option/ResearchWorkspace/SafeRouterLink`). It renders `Link` inside a router and `<a href>` outside one. The web app's react-router shim exports `useInRouterContext`.
- **Stale runs:** after every `await` in the hook, re-check `currentRun(binding)` (and `isCurrent()` inside `perform`) before writing to the store, as `control` does.
- **Timers in tests:** `vitest.setup.ts` defines no `jest` global, so Testing Library's `waitFor` never times out under `vi.useFakeTimers`. Tests that wait on the hook's 1.5 s polls use real timers and `waitFor(…, { timeout: 5000 })`. Fake timers are only for the `ExecutionPanel`-only elapsed test, with `act(() => vi.advanceTimersByTime(…))` and synchronous queries.
- **Text in `<pre>`:** a `<pre>` holds the whole JSON, so assert output text with regex matchers (`screen.getByText(/Hello Ada/)`).
- **CHANGELOG:** #5842 appends five lines at the end of `### Fixed`, and #5861 has no lines yet. To keep #5861's rebase clean, add one combined line at the top of `### Added`, directly under the heading, and nothing in `### Fixed`.
- **Out of scope:** the deprecated antd `Timeline` `items` API (TASK-16535.26), and an `include_outputs` flag for the 1.5 s steps poll (follow-up noted in #5842).
- **Commands:**
  - Unit tests: `cd apps/packages/ui && bunx vitest run <paths>`.
  - The editor tests: `bunx vitest run src/components/WorkflowEditor src/store/__tests__ src/hooks/__tests__/useWorkflowEditorApi.test.ts src/services/__tests__/workflow-editor-definition.test.ts src/routes/__tests__/option-workflow-editor-shell.test.tsx`.
  - Type check: `cd apps/packages/ui && bun run typecheck`. The baseline is 69 pre-existing errors. A task passes when none are in its files.
  - Lint: `cd apps && tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <changed files>`. Do not use `bunx eslint`, which fetches an incompatible eslint 10.
- **Tests:** add new integration tests to `apps/packages/ui/src/components/WorkflowEditor/__tests__/WorkflowEditor.server-integration.test.tsx` and follow its `io.request` mock. Keep each test's server responses consistent with the zod schemas in `services/tldw/workflows.ts`.
- **Commits:** end every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A step with no output, or a server that does not send outputs (one without #5842).** The step's output area reads "No output was returned for this step." and nothing breaks. Pinned in Task 1.
2. **Reset, then a new run.** The new run must not show the old run's step output, and its timer must not start from the old run's last value. Pinned in Tasks 1 and 2.
3. **The run's saved version cannot be fetched** (deleted, 404, network error). The approval card still shows, with the default text, and Approve and Reject still work. Pinned in Task 3.
4. **Retry clicked twice, or the first poll after Retry still reading the old failure.** One POST is sent, and the panel does not settle back on "failed". Pinned in Task 4.
5. **No server configured.** The notice links to server settings. Save and Start run say why they are off. Nothing else on the page shows the same message a second time. Pinned in Task 5.

## Settled before execution (from source, 2026-12-19)

- **Each saved version is its own definition row** (`POST /workflows/{id}/versions` calls `create_definition`). So `GET /api/v1/workflows/{run.workflow_id}` returns exactly the version the run executes, and the editor's `getWorkflowDefinition` already checks its identity.
- **`GET /runs/{id}/steps` is ordered by `started_at`, then `step_run_id`** (`Workflows_DB.list_step_runs`). The step before the waiting step in that list is the one whose output the approval step receives as `prev`.
- **A waiting step's outputs are only `{__status__, assigned_to}`** (the wait payload, built at `engine.py:2105-2111`; `_handle_adapter_wait_state` at `:1198` stores it as the run's outputs). The run's `outputs` while waiting are the same object, so they are not the data to review.
- **Retry** (`POST /api/v1/workflows/runs/{id}/retry`) answers `{"ok": true, "result": …}`. The result is `applied`, `already_applied`, `invalid_state` or `not_found`. It resumes the same run id from the failed step. The status changes in a background task, so the first poll can still read the old failure. The claim clears `ended_at` (`Workflows_DB.py:2456`). The route is served by the generic `control_run` (declared first); the answer has the same shape.
- **Retry safety** is `investigation.primary_failure.retry_recommendation`: `safe`, `conditional` or `unsafe` (`failures._classify_retry_recommendation`). The server's retry endpoint does not check it.
- **Credential failures have no reason code.** A rejected provider key fails with `ChatAuthenticationError("The provider rejected the credential while listing its models.")`, which normalizes to `runtime_error`. The UI recognizes the message text. A follow-up task asks the server for a reason code.
- **The red not-configured text** is the owner-load failure, for example `config-service.ts`'s "tldw server API key is missing. Open Settings → tldw server and configure an API key before continuing.". `useWorkflowEditorApi` shows it through `showError`. That is the editor's `role="alert"` banner when the Run panel is closed (`WorkflowEditor.tsx:620`), and `ExecutionPanel.tsx:315` when it is open.
  - Confirmed live 2026-12-19: local backend up, web app on :18880, no stored client config. The page shows the red banner "tldw server is not configured. Open Settings → tldw server and set the server URL and API key." under the toolbar, with no link, and Save is disabled.
  - With the backend down, the app never reaches the editor: it shows its own "Backend readiness check failed" screen, which already links to Server settings.
  - Task 5's test uses this message.
- **Selection:** a canvas click calls `setSelectedNodes` and leaves the Run panel open. The store's `selectNode` also sets `sidebarPanel: "config"`.
- **Field labels:** the server schema's `wait_for_human` fields are `instructions`, `assigned_to_user_id`, `form_schema` and `timeout_seconds`. The registry's Human Approval overrides use other keys (`promptMessage`, …), so these fields show generated labels such as "Assigned To User Id".
- Settings routes: `/settings/tldw` and `/settings/provider-keys`.
- **Retry wording elsewhere:** `WorkflowRunInspector` (used only by `ExecutionPanel`) shows a "Retryable" chip from `failure.retryable`. In the audit's case (`runtime_error`, retryable, recommendation `unsafe`) that contradicts the new Retry text. Task 4 changes the chip.
- **Two existing tests name the rename button by its text:** `WorkflowEditor.server-integration.test.tsx:301` and `WorkflowEditor.unsaved.test.tsx:96`. Task 5 updates them.

---

### Task 1: Step outputs and the run's result (TASK-16535.4)

**Files:**
- Create: `apps/packages/ui/src/components/WorkflowEditor/RunOutput.tsx`
- Create: `apps/packages/ui/src/components/WorkflowEditor/__tests__/RunOutput.test.tsx`
- Modify: `apps/packages/ui/src/types/workflow-editor.ts` (`WorkflowRunStepSummary`, `StepExecutionState`)
- Modify: `apps/packages/ui/src/services/tldw/workflows.ts` (`getWorkflowRunSteps` schema)
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (`project`)
- Modify: `apps/packages/ui/src/store/workflow-editor.ts` (`selectNode`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx`
- Test: `WorkflowEditor.server-integration.test.tsx`

**Interfaces:**
- Produces:
  - `formatRunOutput(value: unknown): string` and `RUN_OUTPUT_PREVIEW_CHARS = 2000` from `RunOutput.tsx`.
  - `<RunOutput value={unknown} truncated?: boolean emptyText?: string />` from `RunOutput.tsx`. `emptyText` defaults to "No output was returned for this step."
  - `StepExecutionState.outputTruncated?: boolean`. Its existing `output?: unknown` holds the step's outputs.
  - `WorkflowRunStepSummary` gains `started_at?`, `ended_at?` (`string | null`), `error?: string | null`, `outputs?: unknown` and `outputs_truncated?: boolean`.
  - Store: `selectNode(nodeId: string, addToSelection?: boolean, openConfig?: boolean)`. `openConfig` defaults to `true`; `false` leaves `sidebarPanel` unchanged.

- [ ] **Step 1: Write the failing tests**
  - `RunOutput.test.tsx`:
    - `formatRunOutput("Hello Ada")` is `"Hello Ada"`;
    - `formatRunOutput({ message: "Hello Ada" })` is `'{\n  "message": "Hello Ada"\n}'`;
    - `formatRunOutput(undefined)` and `formatRunOutput(null)` are `""`.
  - `RunOutput.test.tsx`, rendering:
    - `<RunOutput value={undefined} />` shows "No output was returned for this step.";
    - `<RunOutput value={null} truncated />` shows "This output is over 64 KB, so the server did not send it.";
    - a 2,500-character string shows its first 2,000 characters followed by "…", and a button "Show all (2500 characters)" with `aria-expanded="false"`. Clicking it shows all 2,500 characters and a button "Show less" with `aria-expanded="true"`.
  - Server integration test, `it("shows the output of the step selected in the timeline, and the run's result")`:
    - the run succeeds with `outputs: { text: "Clean: hello" }`;
    - the steps are `clean` with `outputs: { text: "hello" }` and `render` with `outputs: { text: "Clean: hello" }`.
    - Assert a heading "Result" above `"Clean: hello"`.
    - Click the timeline button named "Text Clean". Assert a heading `Output of "Text Clean"`, text matching `/"text": "hello"/`, `aria-current="true"` on that button, and `useWorkflowEditorStore.getState().sidebarPanel` still `"execution"`.
    - Then `act(() => useWorkflowEditorStore.getState().setSelectedNodes(["render"]))` (a canvas click). Assert the heading `Output of "Template Render"`.
  - Server integration test, `it("shows no previous run's step output after Reset and a new run")`. Finish a run and select `clean`. Click Reset, then start a second run whose steps list is empty. Assert no heading that starts with `Output of`. This guard already passes before the change, because `resetExecution` clears `nodeStates`.
  - Server integration test, `it("says a completed run returned no result")`: a succeeded run with `outputs: null`. Assert the heading "Result" and "The run returned no result."
  - Server integration test, `it("shows a waiting step as waiting, not its status object")`: a `waiting_human` run. Select the waiting step. Assert "Waiting for a reviewer." and no `__status__`.
  - Update the existing test "dispatches valid inputs once and displays actual server steps and output" only if its assertions name the old "Server output" heading.

- [ ] **Step 2: Run them and see them fail**

Run: `bunx vitest run src/components/WorkflowEditor/__tests__/RunOutput.test.tsx src/components/WorkflowEditor/__tests__/WorkflowEditor.server-integration.test.tsx`
Expected: FAIL. `RunOutput` does not exist, and there is no "Result" heading or timeline button.

- [ ] **Step 3: Implement**
  - `RunOutput.tsx`:
    - a `<pre>` with `whitespace-pre-wrap break-words` and the existing panel styles;
    - the preview is `text.slice(0, RUN_OUTPUT_PREVIEW_CHARS) + "…"` while collapsed;
    - local `useState` for expanded.
  - The `getWorkflowRunSteps` schema adds `outputs: z.unknown().optional()` and `outputs_truncated: z.boolean().optional()` and keeps `.passthrough()`.
  - `project` sets `output: step.outputs` and `outputTruncated: step.outputs_truncated === true` on each node state.
  - `ExecutionPanel`:
    - Each timeline entry's label is a `<button type="button">`, with `aria-current="true"` on the selected one. It calls `selectNode(node.id, false, false)`.
    - The selected step is `selectedNodeIds[0]` when exactly one node is selected and it has a node state. Under the timeline, show an `h4` `Output of "<node.data.label>"` and `<RunOutput key={stepId} value={state.output} truncated={state.outputTruncated} />`. Keying by step id resets "Show all". A step whose status is `waiting_human` or `waiting_approval` shows "Waiting for a reviewer." instead.
    - Replace the "Server output" block: when `status === "completed"`, show an `h4` "Result" and `<RunOutput value={api?.output ?? undefined} emptyText="The run returned no result." />`.
    - While a run waits or fails, show no run outputs block.

- [ ] **Step 4: Run them and see them pass, then run the editor tests**

Expected: all pass, and the full output has no "Maximum update depth".

- [ ] **Step 5: Type check, lint the changed files, commit**

```bash
git commit -m "feat(workflow-editor): show each step's output and the run's result (TASK-16535.4)"
```

### Task 2: Elapsed time from the run's own times (TASK-16535.16)

**Files:**
- Modify: `apps/packages/ui/src/types/workflow-editor.ts` (`ServerWorkflowRun`)
- Modify: `apps/packages/ui/src/services/tldw/workflows.ts` (`runSchema`)
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (`project`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (elapsed)
- Test: `WorkflowEditor.server-integration.test.tsx`, `ExecutionPanel.design-system.test.tsx` (or a new `ExecutionPanel.elapsed.test.tsx` if that file's setup does not fit)

**Interfaces:**
- Produces: `ServerWorkflowRun.created_at?`, `started_at?` and `ended_at?`, each `string | null`.

- [ ] **Step 1: Write the failing tests**
  - Integration test, `it.each(["succeeded", "failed", "cancelled"])("shows a %s run's whole duration from the run's own start and end")`:
    - The run has `started_at: "2026-12-19T10:00:00Z"` and `ended_at: "2026-12-19T10:00:07Z"`.
    - Two steps: one runs from 10:00:00 to 10:00:01, then a `wait_for_human` step runs from 10:00:01 to 10:00:01.
    - Assert the header shows "0:07". Step times alone would give "0:01", the audit's bug.
    - For `failed`, mock `GET …/investigation` with a minimal valid investigation.
  - Integration test, `it("falls back to step times when the server sends no run times")`: the same run without the three run timestamps. Assert "0:01".
  - Elapsed unit test, `it("never shows a smaller elapsed time when the run finishes")`, with `vi.useFakeTimers()`. Render `ExecutionPanel` with the store at `runId: "r1"`, `status: "running"`, `startedAt: T0`.
    - Advance the clock to T0 + 11,200 ms. Assert "0:11".
    - Set `status: "completed"` and `completedAt: T0 + 10,000`. Assert still "0:11", because it is within 2 s.
    - With `runId: "r3"`, run to "0:15", then complete at T0 + 10,000. Assert "0:10": a gap over 2 s is clock skew, so the server's figure wins.
    - With `startedAt` 3 s in the future, assert "0:00", never a negative time.
    - Set `runId: "r2"`, `startedAt: T0`, `completedAt: T0 + 7,000`. Assert "0:07", because a new run is not clamped by the old one.

- [ ] **Step 2: Run them and see them fail**

Expected: "0:01" where "0:07" is asserted, and "0:10" where "0:11" is asserted.

- [ ] **Step 3: Implement**
  - `runSchema` adds the three timestamps as `z.string().nullable().optional()`.
  - `project`:
    - `startedAt` = `timestamp(run.created_at) ?? timestamp(run.started_at) ??` the earliest step start `?? previous.startedAt`. Use `created_at` first: the time runs from Start run, queue included, and does not jump when the run leaves the queue.
    - When terminal, `completedAt` = `timestamp(run.ended_at) ??` the latest step end.
  - `ExecutionPanel`:
    - Clamp the computed seconds to at least 0.
    - Keep a ref `{ runId, seconds }` of the last value shown. While `runId` is unchanged, show the ref's value when the computed value is lower by at most 2 s, and otherwise show the computed value. Reset the ref when `runId` changes.
    - Add a `ponytail:` comment. The client timer ticks past the end until the next poll (1.5 s) sees it, so the finished figure can sit up to 2 s above the server's. A client clock more than 2 s ahead of the server's still drops to the server's figure on finish. Upgrade path: estimate clock skew from a server `Date` header.

- [ ] **Step 4: Run them and see them pass, then run the editor tests**

- [ ] **Step 5: Type check, lint the changed files, commit**

```bash
git commit -m "fix(workflow-editor): elapsed time comes from the run's own start and end (TASK-16535.16)"
```

### Task 3: The approval card shows the instructions and the data to review (TASK-16535.3)

**Files:**
- Modify: `apps/packages/ui/src/types/workflow-editor.ts` (`HumanApprovalRequest`)
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (`refresh`, `project`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (approval card)
- Test: `WorkflowEditor.server-integration.test.tsx`

**Interfaces:**
- Consumes: `RunOutput` (Task 1), and `getWorkflowDefinition(id, options)` from `services/tldw/workflows.ts`.
- Produces:
  - `HumanApprovalRequest` gains `reviewLabel: string` and `dataTruncated?: boolean`.
  - `DEFAULT_APPROVAL_INSTRUCTIONS` in `useWorkflowEditorApi.ts`, with the exact text "Check the output below. Approve to let the run continue, or reject it."

- [ ] **Step 1: Write the failing tests**

Shared setup:
- a canvas with a Log step `greet`, labelled "Log", and a Human Approval step `review`;
- the run status is `waiting_human`;
- the steps are `greet` (succeeded, `outputs: { message: "Hello Ada" }`) and `review` (waiting_human, `outputs: { __status__: "waiting_human", assigned_to: "1" }`);
- `GET /api/v1/workflows/17` returns `{ id: 17, name, version: 1, is_active: true, definition: { name, version: 1, steps: [...] } }`. Its `review` step has `config.instructions: "Saved text: check the greeting is polite."`.

The tests:
- `it("shows the saved version's instructions and the previous step's output on the approval card")`:
  - set the live canvas's `review` config to `{ instructions: "Live canvas text" }`;
  - assert "Saved text: check the greeting is polite.", the label `Output of "Log"` and "Hello Ada";
  - assert no "__status__" and no "Live canvas text".
- `it("shows default instructions when the step has none")`: the definition's `review` config is `{}`. Assert "Check the output below. Approve to let the run continue, or reject it."
- `it("still offers Approve and Reject when the saved version cannot be read")`:
  - `GET /api/v1/workflows/17` throws;
  - assert the default text, and that Approve is enabled;
  - assert that clicking Approve sends `POST …/steps/review/approve`.
- `it("labels the run inputs when the approval step runs first")`: the steps list holds only `review`. Assert the label "Run inputs" and the run's input value.
- `it("fetches the saved version once while the run waits")`: with real timers, `waitFor` until a second steps request arrives (`{ timeout: 5000 }`). Assert one `GET /api/v1/workflows/17`.
- `it("drops a held approval fetch when the canvas is replaced")`: hold `GET /api/v1/workflows/17` on a promise, click New Workflow (confirm the discard if asked), then resolve it. Assert `runId` is `null` and no approval card shows.

- [ ] **Step 2: Run them and see them fail**

Expected: the card shows "Review the server-provided step output before responding." and the `__status__` JSON.

- [ ] **Step 3: Implement**
  - In `refresh`, after loading run and steps: when the run is waiting, `await runDefinition(binding)`, then return unless `currentRun(binding)` still holds. `runDefinition` is a new helper that caches `{ runId, definition: SavedWorkflowDefinition | null }` in a ref. A failed fetch is cached as `null` for the rest of the run, and the card falls back to the default text.
  - Pass the definition to `project(run, steps, definition)`.
  - In `project`:
    - The waiting entry is the last step whose status equals the run status.
    - The previous entry is the one before it in `steps`.
    - `promptMessage` = the trimmed string `definition.steps[id === waiting.step_id].config.instructions`, else `DEFAULT_APPROVAL_INSTRUCTIONS`.
    - When a previous entry exists: `dataToReview` = its `outputs`, `dataTruncated` = its `outputs_truncated === true`, and `reviewLabel` = `Output of "<label>"`. This holds even when its outputs are null or absent.
    - Only when there is no previous entry: `dataToReview` = `run.inputs` and `reviewLabel` = "Run inputs".
    - This applies to every waiting step, including `deep_research_wait`, which then shows the default text and the previous output. The label is the canvas node's `data.label` for that step id, falling back to the step's `name`, then its id.
  - Card:
    - the title becomes "Approval required";
    - then `promptMessage`;
    - then an `h4` with `reviewLabel` and `<RunOutput value={dataToReview} truncated={dataTruncated} />`, replacing the raw `JSON.stringify` block.
  - Update any existing assertion that names "Approval Required" or the old default text.

- [ ] **Step 4: Run them and see them pass, then run the editor tests**

- [ ] **Step 5: Type check, lint the changed files, commit**

```bash
git commit -m "feat(workflow-editor): the approval card shows the saved instructions and the output to review (TASK-16535.3)"
```

### Task 4: Retry a failed run that is safe to retry (TASK-16535.6)

**Files:**
- Create: `apps/packages/ui/src/components/WorkflowEditor/failure-fixes.ts`
- Create: `apps/packages/ui/src/components/WorkflowEditor/__tests__/failure-fixes.test.ts`
- Modify: `apps/packages/ui/src/services/tldw/workflows.ts` (new `retryWorkflowRun`)
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (new `retry`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (failed-run section)
- Modify: `apps/packages/ui/src/components/Common/Workflow/WorkflowRunInspector.tsx` (retry chip) and its test (`:88` asserts "Retryable")
- Test: `WorkflowEditor.server-integration.test.tsx`

**Interfaces:**
- Consumes: `SafeRouterLink` from `@/components/Option/ResearchWorkspace/SafeRouterLink`.
- Produces:
  - `retryWorkflowRun(runId: string, options: WorkflowRequestOptions): Promise<"applied" | "already_applied" | "invalid_state" | "not_found">`. It parses `{ ok: true, result }`.
  - `api.retry(): Promise<void | undefined>`, which runs through `perform` like `control`.
  - `knownFailureFix(...messages: Array<string | null | undefined>): { text: string; linkLabel: string; to: string } | null`.

- [ ] **Step 1: Write the failing tests**
  - `failure-fixes.test.ts`:
    - "The provider rejected the credential while listing its models." gives `{ text: "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.", linkLabel: "Open provider keys", to: "/settings/provider-keys" }`;
    - so does "OpenAI API key not configured";
    - `knownFailureFix("Template error: x", null)` gives `null`.
  - Integration tests. Each starts from a failed run (`ended_at: "2026-12-19T10:00:05Z"`) with an investigation whose `primary_failure` sets `retry_recommendation`:
    - `it("retries a run the server reports as safe to retry and follows the new attempt")`:
      - the recommendation is `safe`;
      - clicking "Retry failed step" sends exactly one `POST /api/v1/workflows/runs/<id>/retry` (click twice);
      - the server answers `{ ok: true, result: "applied" }`;
      - the first poll after the POST still returns the old failed run (same `ended_at`), and later polls return `running`, then `succeeded`;
      - assert the store ends at `completed` with the same `runId`, and that the panel never shows Retry again after the click.
    - `it("shows a refused retry as refused")`: the POST answers `{ ok: true, result: "invalid_state" }`. Assert the text "Retry refused: the run is no longer in a failed state.", no `invalid_state` on the page, status still `failed`, and no steps poll started by the retry.
    - `it("asks before retrying a step whose retry needs review")`: the recommendation is `conditional`. Clicking Retry opens the dialog "Retry the failed step?". Confirming sends the POST, and cancelling sends nothing.
    - `it("offers no Retry for an unsafe failure and says why")`: `unsafe` with category `definition`. Assert no "Retry failed step", the text "Retry isn't offered: the workflow or its inputs need a change first.", and the chip "Not safe to retry" with no "Retryable".
    - `it("says nothing about retry while diagnostics load or when they fail")`: hold the investigation request, then make it fail. Assert no "Retry isn't offered" and no "Retry failed step" in either state.
    - `it("names the fix for a rejected provider key")`:
      - render inside `MemoryRouter`;
      - `error_summary` is "The provider rejected the credential while listing its models.";
      - assert the fix text, and a link "Open provider keys" with `href="/settings/provider-keys"`.

- [ ] **Step 2: Run them and see them fail**

- [ ] **Step 3: Implement**
  - `retry`:
    - Requires the current run binding.
    - Before the POST, set `retryWatch.current = { runId, endedAt: <ended_at of the last projected run, kept in a ref by project>, until: Date.now() + 15_000 }`.
    - After the POST, return unless `isCurrent() && currentRun(binding)`.
    - On `applied` or `already_applied`, set the store to `{ status: "queued", runInvestigation: null, runInvestigationError: null, error: null, completedAt: undefined }` and `await refresh(binding)`.
    - Otherwise, clear the watch and throw `Retry refused: <reason>.`. The reason is "the run is no longer in a failed state" for `invalid_state` and "the run no longer exists" for `not_found`. No raw codes.
  - `refresh`: when `retryWatch` matches this run, the run is `failed` and its `ended_at` equals the watched value before `until`, do not project. Schedule the next poll in 1,500 ms and return. Any other read clears the watch.
  - `ExecutionPanel`, in the failed-run section, above the inspector. Here `recommendation = runInvestigation?.primary_failure?.retry_recommendation`:
    - `safe`: a button "Retry failed step" with `RotateCcw`, disabled while `!api?.ready || api.pending`.
    - `conditional`: the same button. It first calls `confirmDanger({ title: "Retry the failed step?", content: "This step may already have had side effects, such as a message sent or a file written. Check them before retrying.", okText: "Retry" })`.
    - `unsafe`, shown only once the investigation has loaded: the text `Retry isn't offered: <reason>`. The reason by `category` is:
      - `definition`: "the workflow or its inputs need a change first.";
      - `policy`: "a policy refused this step.";
      - otherwise: "the server says repeating this step isn't safe."
    - No recommendation (loading, failed or absent): say nothing about retry.
    - When `knownFailureFix(primary_failure?.error_summary, error)` returns a fix, show an `Alert variant="info"` with its text and `<SafeRouterLink to={fix.to}>{fix.linkLabel}</SafeRouterLink>`.
  - `WorkflowRunInspector`: when `retry_recommendation` is set, the chip shows "Safe to retry" (success), "Retry needs review" (warning) or "Not safe to retry" (secondary). Without it, the chip keeps its current `retryable` text. Update its test.
  - `failure-fixes.ts` matches `/provider\b.*\bcredential|api[ _-]?key/i`, so SMTP or webhook credential errors don't link to provider keys. It has a `ponytail:` comment. It matches the server's message text until the server reports a reason code for credential failures (follow-up task).

- [ ] **Step 4: Run them and see them pass, then run the editor tests**

- [ ] **Step 5: Type check, lint the changed files, commit**

```bash
git commit -m "feat(workflow-editor): retry a failed run the server reports as safe to retry (TASK-16535.6)"
```

### Task 5: Rename cue, approver field and connection notice (TASK-16535.19, UI half)

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/WorkflowEditor.tsx` (name button and input, Save tooltip, connection notice)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/step-registry.ts` (`wait_for_human.configSchema`)
- Modify: `apps/packages/ui/src/hooks/useWorkflowEditorApi.ts` (`connectionError`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (Start run hint)
- Modify: `apps/tldw-frontend/e2e/utils/page-objects/WorkflowEditorPage.ts` (name selectors)
- Test: `WorkflowEditor.server-integration.test.tsx`, `NodeConfigPanel.test.tsx`

**Interfaces:**
- Consumes: `SafeRouterLink`.
- Produces: `api.connectionError: string | null`. It is the owner-load failure message, and `null` once the owner resolves.

- [ ] **Step 1: Write the failing tests**
  - Integration test, `it("shows that the workflow name can be renamed")`:
    - a button named `Rename workflow "C12 text workflow"` shows the name as its text;
    - clicking it shows a textbox named "Workflow name".
  - `NodeConfigPanel.test.tsx`, `it("labels Human Approval's approver as optional and says who it defaults to")`:
    - the server schema for `wait_for_human` has `instructions` and `assigned_to_user_id`, and no `required`;
    - assert the labels "Instructions for the reviewer" and "Approver (user ID, optional)";
    - assert the text "Leave empty to assign the person who starts the run." as a placeholder or tooltip, the way the panel shows descriptions;
    - assert no required marker on the approver field.
  - Integration test, `it("links to server settings when the server is not configured and says why Save and Run are off")`:
    - render inside `MemoryRouter`;
    - `io.loadOwner.mockRejectedValue(new Error("tldw server is not configured. Open Settings → tldw server and set the server URL and API key."))`;
    - assert an alert titled "Not connected to the tldw server" with that message and "Save and Run stay off until the editor connects.";
    - assert a link "Open server settings" with `href="/settings/tldw"`;
    - assert that the Save button's `aria-describedby` names the alert's id;
    - assert that the Run panel shows "Connect to the tldw server to run workflows." and that Start run's `aria-describedby` names that text's id;
    - assert the message appears once on the page.
  - Update the two existing tests that find the name button by its text (`WorkflowEditor.server-integration.test.tsx:301`, `WorkflowEditor.unsaved.test.tsx:96`) to use the new accessible name.

- [ ] **Step 2: Run them and see them fail**

- [ ] **Step 3: Implement**
  - Name button:
    - `aria-label={\`Rename workflow "${workflowName}"\`}` and `title="Rename"`;
    - a `Pencil` icon (lucide, `aria-hidden`, `w-3 h-3`) after the name;
    - the edit `Input` gets `aria-label="Workflow name"`.
  - `wait_for_human.configSchema`: add two overrides, keeping the existing entries.
    - `{ key: "instructions", type: "textarea", label: "Instructions for the reviewer", description: "What the reviewer should check. Shown on the approval card." }`
    - `{ key: "assigned_to_user_id", type: "text", label: "Approver (user ID, optional)", description: "Leave empty to assign the person who starts the run." }`
  - Hook: the owner-load `.catch` sets `connectionError` instead of calling `showError`. A resolved owner clears it.
  - `WorkflowEditor`, when `api.connectionError` is set:
    - render `<Alert variant="warning" title="Not connected to the tldw server">`. `AlertProps` has no `id`, so put `id="workflow-connection-notice"` on a `<span>` holding the message and " Save and Run stay off until the editor connects.". Add `<SafeRouterLink to="/settings/tldw">Open server settings</SafeRouterLink>` after the span;
    - Save gets `aria-describedby="workflow-connection-notice"`. antd's Tooltip replaces its child's `aria-describedby` (`@rc-component/tooltip` 1.4.0, `lib/Tooltip.js:79`), so the Tooltip wraps a `<span>` that holds the Button. `ref={saveButton}` stays on the Button.
  - The Save tooltip title, in order:
    - `connectionError` set: "Connect to the tldw server to save";
    - not ready: "Connecting to the tldw server…";
    - no unsaved changes: "No unsaved changes";
    - otherwise: "Save (Ctrl/Cmd+S)".
  - `ExecutionPanel`: when `api?.connectionError` is set and the run is idle, show `<p id="workflow-run-disabled-reason">Connect to the tldw server to run workflows.</p>`. Only then does Start run get `aria-describedby="workflow-run-disabled-reason"`.
  - Page object:
    - `workflowNameDisplay` becomes `this.page.getByRole("button", { name: /^Rename workflow/ })`;
    - `workflowNameInput` becomes `this.page.getByRole("textbox", { name: "Workflow name" })`.

- [ ] **Step 4: Run them and see them pass, then run the editor tests**

- [ ] **Step 5: Type check, lint the changed files (including the page object, with `tldw-frontend`'s eslint config), commit**

```bash
git commit -m "feat(workflow-editor): rename cue, optional approver field, and a connection notice that links to settings (TASK-16535.19)"
```

### Task 6: Verify, record and fold into #5861

**Files:**
- Modify: `CHANGELOG.md`: one combined line at the top of `[Unreleased]` → `### Added` (see Global Constraints).
- Modify: this plan (evidence)

- [ ] **Step 1: Add the CHANGELOG line.** It covers the run panel changes and ends with "(TASK-16535.3, .4, .6, .16, .19)".
- [ ] **Step 2: Run the editor tests, the shell performance test, both type checks, lint, `run_local_ci.py --fast --base origin/dev --no-pytest` and `node Helper_Scripts/ci/check-shared-hooks.mjs`.**
  - Expected:
    - all editor tests pass, with 0 "Maximum update depth";
    - `entry-shell-performance.test.ts` passes;
    - the UI type check has 69 errors and tldw-frontend has 0;
    - lint is clean, and local CI and the shared hooks pass.
- [ ] **Step 3: Local stack.**
  - Start the backend from #5842's head, so it serves step outputs and run times, on `127.0.0.1:18800` with `AUTH_MODE=single_user` and the e2e key.
  - Run `e2e/workflows/tier-3-automation/workflow-editor.spec.ts` and the Workflow Editor case of `stage4-axe-high-risk-routes.spec.ts`. Expected: all pass.
- [ ] **Step 4: Live checks (Playwright, Chrome), each recorded in this plan:**
  - a Log step's "Hello Ada" shows when its timeline entry is selected, and when its node is clicked;
  - the approval card shows the saved instructions and "Hello Ada";
  - after Approve, the elapsed time does not drop and "Result" shows;
  - an LLM step with no provider key fails and shows the provider-keys link;
  - the Retry state matches the server's recommendation;
  - the not-configured page shows the notice and link;
  - the name button's accessible name.
- [ ] **Step 5: Whole-branch review** in a clean subagent, on the range `0a2a65c7ff..HEAD`. Fix Critical and Important findings in one wave and re-review the fixes.
- [ ] **Step 6: Fold.**
  - Trial merges with `git merge-tree --write-tree`, against `origin/dev` and against #5842's head (`origin/fix/workflows-retry-400-and-offloop-terminate`). Both must be conflict-free before the push.
  - `git push origin feat/workflow-editor-run-results:fix/workflow-editor-palette-steps`, a fast-forward.
  - Check that #5861 is still armed at 2026-12-18T05:59:17Z.
  - Update its title and body, with the evidence and the Change summary waiver section.
- [ ] **Step 7: Backlog close-out**, on `chore/workflow-editor-quick-wins-closeout`, with backlog-py:
  - mark TASK-16535.3, .4, .6, .16 and .19 Done, with evidence notes;
  - file a follow-up asking the server for a reason code on credential failures, so `failure-fixes.ts` can stop matching text;
  - run `check_backlog_task_ids.py`, then push.

## Execution evidence (2026-12-19)

Executed task by task (an implementer and a task review per task, one whole-branch review, one fix wave with a scoped re-review). Commits on `feat/workflow-editor-run-results`, on top of #5861's 0a2a65c7ff: 72d636ebd0 (Task 1), ce083bc992 (Task 2), 7ad30a53bd (Task 3), 3bc4606110 + 38dc984859 (Task 4 and its fix round), ab6cd020cc (Task 5), c36496d119 (CHANGELOG), b2dbbc19d0 (whole-branch review fixes).

Changes from the plan, with reasons:
- Task 2 keeps the last value shown in `useState` (adjusted during render), not a ref, because the repo's `react-hooks/refs` lint rule forbids reading refs during render. The behaviour is the same.
- Task 4: a retry refused with `invalid_state` clears the retry watch and refreshes the run once, so the panel shows the run's real status next to the refusal message. The watch is also cleared when the POST fails.
- Task 3: a saved version that cannot be loaded is still fetched only once per run, but the card now says "This step's saved instructions could not be loaded. …" rather than showing the default text as if the author wrote none.
- Whole-branch review fixes: the rename button keeps its Pencil and an ellipsis on long names; the timeline says "Select a step to see its output." until a step is selected; the approval card's output resets per approval step.
- Step 2: the shared-hooks check lives at `apps/tldw-frontend/scripts/check-shared-hooks.mjs`, not `Helper_Scripts/ci/`.

Step 2 gates, at c36496d119:
- Editor and `Common/Workflow` tests: 98 files, 1001 passed, 0 "Maximum update depth".
- `entry-shell-performance.test.ts`: 63 passed.
- Type checks: UI 69 errors, all from before this work and none in the changed files; tldw-frontend 0.
- eslint on the changed files: clean.
- `run_local_ci.py --fast --base origin/dev --no-pytest`: passed.
- `check-shared-hooks`: 0 failures.
- After the fix wave, at b2dbbc19d0: the editor tests passed (98 files, 1003 passed), the type check still had 69 errors with none in the changed files, and lint was clean.

Step 3: the backend ran from #5842's head (d1f578e24c) on 127.0.0.1:18800 in single-user mode.
- `workflow-editor.spec.ts`: 9/9 passed, both before and after the fix wave.
- Stage 4 axe check of the Workflow Editor: 1/1 passed, both before and after.

Step 4: live checks in headless Chrome against that backend, with the server config stored the way the e2e helper stores it.
- **Rename button.** Its accessible name is `Rename workflow "Untitled Workflow"` and its title is "Rename". With a 66-character name the button stays 180 px wide, the Pencil stays inside it, and the name ends in an ellipsis.
- **Save tooltip.** It reads "No unsaved changes" on a fresh load, "Save (Ctrl/Cmd+S)" after an edit, and "Connect to the tldw server to save" when the editor is not configured.
- **Approval card.** It shows the saved instructions "Check that the greeting uses the right name." and, under `Output of "Greet"`, the log output with "Hello Ada".
- **Step outputs.** Selecting "Greet" in the timeline sets `aria-current` and shows `Output of "Greet"` with "Hello Ada". "Done" shows its own output. Clicking the node keeps the selection, and the Run panel still shows that output.
- **Elapsed time.** It held at 0:03 across 16 samples taken after Approve, then the run completed and "Result" appeared.
- **Missing provider key.** An `llm` step for OpenAI with no key failed with "The provider rejected the credential while listing its models.". The panel showed the fix text and the "Open provider keys" link to `/settings/provider-keys`.
- **Retry state.** The server's recommendation was `unsafe`. The panel showed "Retry isn't offered: the server says repeating this step isn't safe.", the chip "Not safe to retry", and no Retry button.
- **Not configured** (server URL set, no API key):
  - The notice "Not connected to the tldw server" shows the message followed by "Save and Run stay off until the editor connects.", with "Open server settings" linking to `/settings/tldw`.
  - Save is disabled and its `aria-describedby` is `workflow-connection-notice`.
  - Start run is disabled and its `aria-describedby` is `workflow-run-disabled-reason`, which reads "Connect to the tldw server to run workflows."
- **Not checked live:** the "Connecting to the tldw server…" tooltip, which only shows for a moment during the connection.
- **Test-setup note:** when the API key is only baked in through `NEXT_PUBLIC_X_API_KEY` and not stored, "Open saved" refuses with the scope-changed error. That comes from the shared request-scope check, which this work did not change.
