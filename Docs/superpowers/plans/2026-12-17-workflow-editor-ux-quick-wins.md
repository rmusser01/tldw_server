# Workflow Editor UX Quick Wins Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the six quick-win findings of the 2026-12-17 NN/g audit of `/workflow-editor` (TASK-16535.1, .2, .7, .9, .13, .15) and close the stale TASK-15570.1.

**Architecture:** Three PRs to `dev`, each on its own branch off `origin/dev`:

- **PR A, palette** (TASK-16535.2, .9; TASK-15570.1 close-out):
  - the palette offers only steps that the canvas can save;
  - step names say what the steps do;
  - a prep task makes the editor's test baseline green.
- **PR B, editor shell** (TASK-16535.1, .7, .15):
  - unsaved work is guarded;
  - errors point at the step and the field;
  - statuses read as plain words.
- **PR C, canvas accessibility** (TASK-16535.13): focus ring, edge names, output labels, zoom-control contrast, page title and `<h1>`.

Each PR merges on its own. The PRs share files (`WorkflowCanvas.tsx`, `WorkflowNode.tsx`, `WorkflowEditor.tsx`, `store/workflow-editor.ts`, and `nodes/__tests__/WorkflowNode.test.tsx`, which both PR B and PR C create) but touch different hunks. Whichever PR lands later rebases onto the earlier one.

**Tech Stack:** React 18, TypeScript, Zustand, antd 5, @xyflow/react 12.10.0 (@xyflow/system 0.0.74), vitest with Testing Library (`apps/packages/ui`), Playwright e2e (`apps/tldw-frontend`).

**Spec:** `Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md` and the acceptance criteria of TASK-16535.1, .2, .7, .9, .13 and .15 in `backlog/tasks/`. Both arrive with #5856, which is queued. Until it merges, read them from `origin/docs/workflow-editor-nng-ux-audit`.

## Global Constraints

- **Merging:** PR base is `dev`. Land each PR by arming the merge queue (`gh pr merge <n> --auto --merge`), never by merging directly.
- **Dependencies:** no new ones.
- **UI copy:** sentence case and plain words, except existing step names (for example "Human Approval"). No raw status codes or internal ids in visible text.
- **Confirmations:** use `useConfirmDanger()` from `@/components/Common/confirm-danger`. Never use `window.confirm`.
- **Colours:** theme variables (`rgb(var(--color-…))`) or existing Tailwind tokens only. No new hex values.
- **Strings:** hard-coded English, as in the rest of the editor. i18n is out of scope.
- **Lazy panels:** `NodeConfigPanel` and `ExecutionPanel` stay lazy in `WorkflowEditor.tsx`. Never import them statically, because `apps/tldw-frontend/__tests__/extension/entry-shell-performance.test.ts` forbids it.
- **Commands:**
  - Unit tests: `cd apps/packages/ui && bunx vitest run <paths>`.
  - Type check: `cd apps/packages/ui && bun run typecheck`.
  - Lint: `cd apps && tldw-frontend/node_modules/.bin/eslint --quiet --config tldw-frontend/eslint.config.mjs --suppressions-location tldw-frontend/eslint-suppressions.packages-ui.json <changed files>`. This matches `lint:ui`; the suppressions file allows the store's one existing restricted import. `bunx eslint` fetches an incompatible eslint 10. The `no-explicit-any` at `WorkflowCanvas.tsx:196` predates this work.
  - Type check baseline: the repo has 69 pre-existing errors. A task passes when none are in its files.
  - Editor test set, referred to below as "the editor tests": `bunx vitest run src/components/WorkflowEditor src/store/__tests__ src/hooks/__tests__/useWorkflowEditorApi.test.ts src/services/__tests__/workflow-editor-definition.test.ts src/routes/__tests__/option-workflow-editor-shell.test.tsx`.
- **Backlog edits:** only with backlog-py: `PYTHONPATH=tools/backlog-py/src <repo>/.venv/bin/python -m backlog_py --cwd . task edit …`.
  - TASK-16535.* edits and the audit-doc edit wait until #5856 has merged. They go in the close-out at the end.
- **Commits:** end every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **A saved workflow that holds a now-hidden step** (`branch`, `wait_for_approval`, `retry`, …) must still render with its label and ports. Only the palette hides these steps, and `getStepMetadata` still returns them. Pinned in Task 1.
2. **Selecting a node to fix an error must not clear the error.** Selection changes `nodes` but not `workflowCanvasKey`. Pinned in Task 5.
3. **No false required-field errors.** Only fields the server schema lists as required are flagged, fields hidden by `showWhen` are skipped, and a default the field shows is also stored. Pinned in Task 5.
4. **No leave prompt when nothing is unsaved,** including right after a successful save. Pinned in Task 6.
5. **Switching theme with the editor open:** the zoom controls must follow the theme. CSS variables (not computed colour values) do that. Checked live in Task 7.

## Settled before execution (from source and a test run, 2026-12-17)

- **Baseline (dev 804d4853ee).** 5 of the 20 tests in `WorkflowEditor.server-integration.test.tsx` fail, whether the file runs alone or with the others.
  - Each waits for the lazy `ExecutionPanel`, which takes about 13 s to load cold. Testing Library's default wait is 1 s.
  - With a 30 s wait the first test passes. Task 0 fixes all five by preloading the panel.
- **Refused drags (xyflow).** `isValidConnection` refuses a mismatched drag before `onConnect` runs, so `handleConnect`'s warning never shows.
  - In strict mode an output-to-output or input-to-input drag is refused without calling `isValidConnection` at all.
  - Either way, `onConnectEnd(event, state)` receives `isValid: false` plus `fromNode`, `fromHandle`, `toNode` and `toHandle`. `toHandle` is set whenever the pointer is released over a handle.
- **xyflow names.** `edge.ariaLabel` is honoured. The zoom-control variables are `--xy-controls-button-background-color`, `--xy-controls-button-color` and `--xy-controls-button-border-color`, plus `-hover` variants.
- **Focus outline.** xyflow's rule `.react-flow__node.selectable:focus-visible { outline: none }` matches the specificity of Tailwind arbitrary variants and loads later. Our outline classes need `!`.
- **Approval steps.** `wait_for_approval` and `wait_for_human` run identically; only the status name differs (`engine.py:2095-2101`).
- **Server preflight errors carry no step id.** The audited message "Invalid config for step '<id>': …" comes from `workflows.py:1002-1005`, and preflight wraps it as `code: "definition_invalid"`, `step_id: null` (`workflows.py:1484-1490`). The step must be found from the quoted id in the message.
- **Server-required fields.**
  - The server requires `template` for `prompt` and `milliseconds` for `delay` (default 1000).
  - It requires `assigned_to_user_id` for `wait_for_human` and `wait_for_approval`.
  - The editor's own registry marks other fields required that the server does not (for example `rag_search` "Collection").
  - The client reads `required` from `/step-types`, which is wider than the save validator.
    - Save rejects an empty `prompt` template, `rag_search` and `deep_research` query, `deep_research_select_bundle_fields` fields, `kanban` action, `log` message, `map` items and step, and `wait_for_human` assignee.
    - Save accepts, but the run fails on, the empty `urls` of `rss_fetch`/`atom_fetch`, `notify` url and message, and the media steps' `file_uri`.
    - Flagging all of them is AC#1's intent. The known false case is a media step given `input_path` (or `ocr` given `image_uri`) through the config panel. A `ponytail:` comment marks it.
    - Human Approval will show "Assigned To User Id is required" until TASK-16535.19 AC#2 adds a default assignee. This is true: the server rejects it today (`workflows.py:950-956`).
- **When step schemas load.** They load only after `api.ready` (`WorkflowEditor.tsx:115-120`), while the palette works before that. `newWorkflow()` empties them and they reload. Nodes added before they load need their defaults seeded when they arrive.
- **The canvas key includes node positions.** Moving a node changes `workflowCanvasKey`; selecting one does not.
- **Selection.** The canvas draws selection from `node.selected`. The store's `selectNode` sets only `selectedNodeIds`, and no code outside the store calls it.
- **Prompt step fields.** The registry's `prompt` fields (`model`, `userPromptTemplate`, …) are not mapped by compile, so a new Prompt step can never satisfy the server's `template`.
- **Delay default.** A new Delay node shows the 1000 default but does not store it in `config`.
- **Palette.** It is the only place that lists steps (`NodePalette.tsx:227`, via `getCategorizedSteps`). A search expands every matching category; without a search, Text starts collapsed.
- **Handles.** An `aria-label` on a role-less handle `div` is prohibited (axe `aria-prohibited-attr`), so outputs are named by visible text instead. Output handles sit at `(i+1)/(n+1)` of the node height. With two outputs that is 33% and 67%, which can overlap the header.
- **Axe.** `@axe-core/playwright` is installed in `apps/tldw-frontend/node_modules`; the audit doc is wrong to say it is not.
- **Unused page-object getters.** `importMenuItem` and `exportMenuItem` in `WorkflowEditorPage.ts` (lines 135-143) are unused.

## Still to verify live (in Task 3, Task 6 and Task 7)

- Releasing a drag on an incompatible input, or output-to-output, shows the reason.
- Chrome shows its leave prompt after a canvas edit, and the e2e spec does not hang on it.
- The zoom-control icons reach 3:1 contrast in both themes, and a focused node shows the ring.

---

## PR A: palette (branch `fix/workflow-editor-palette-steps`)

### Task 0: Green baseline for the editor tests

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/__tests__/WorkflowEditor.server-integration.test.tsx`

- [x] **Step 1: Confirm the red baseline.**
  - Run `bunx vitest run src/components/WorkflowEditor/__tests__/WorkflowEditor.server-integration.test.tsx`.
  - Expected: 5 failed and 15 passed, each failure being "Unable to find role="heading" and name "Execution"" or a later control inside the run panel.
- [x] **Step 2: Preload the panel.** Add `beforeAll(async () => { await import("../ExecutionPanel") }, 60_000)` at the top of the file, with a comment that the lazy panel's cold load is slower than Testing Library's 1 s wait.
- [x] **Step 3: Rerun.**
  - Same command. Expected: 20 passed.
  - Done 2026-12-17. The preload fixed the five tests, but mounting the panel in every test pushed a test that was already slow (12.7 s against the 15 s default, at load ~100 on 18 cores) over the limit.
  - The file now also sets `vi.setConfig({ testTimeout: 30_000 })`, following the 75 UI test files that give heavy tests 20-60 s.
  - Result: 20 passed at a load average of 80-122. Any other failure gets superpowers:systematic-debugging, not a larger wait.
- [x] **Step 4: Commit.** Message: `test(workflow-editor): preload the lazy run panel so its tests stop timing out` (0b916f6007).

### Task 1: The palette offers only steps the canvas can connect and save (TASK-16535.2)

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/step-registry.ts`. Change `getAddableSteps` and `getCategorizedSteps`; add `PALETTE_HIDDEN_STEP_TYPES` and `isPaletteStep`.
- Modify: `apps/packages/ui/src/components/WorkflowEditor/connection-validation.ts`. Add `refusedDragReason`.
- Modify: `apps/packages/ui/src/components/WorkflowEditor/WorkflowCanvas.tsx`. Add `onConnectEnd`.
- Test: `__tests__/step-registry.test.ts`, `__tests__/connection-validation.test.ts`

**Interfaces:**
- Produces: `export const PALETTE_HIDDEN_STEP_TYPES: ReadonlySet<string> = new Set<string>()`. It starts empty; Task 2 adds its first entry.
- Produces: `isPaletteStep(step: StepTypeMetadata): boolean`. It is true only when all of these hold:
  - the type is neither `start` nor `end`;
  - the type is not in `PALETTE_HIDDEN_STEP_TYPES`;
  - the step has at least one input and one output whose `dataType` is not `"control"`.
- `getAddableSteps` and `getCategorizedSteps` filter with `isPaletteStep`.
- Produces: `refusedDragReason(state: Pick<FinalConnectionState, "fromNode" | "fromHandle" | "toNode" | "toHandle">, nodes: WorkflowNode[], stepRegistry: StepRegistry): string | null`. Its cases:
  - It returns `null` unless all four of `fromNode`, `fromHandle`, `toNode` and `toHandle` are present.
  - When `fromHandle.type === toHandle.type`, it returns `"Connect an output to an input."`.
  - Otherwise it orients the connection: when `fromHandle.type === "source"` the drag's start is the source, and otherwise the target. Handle ids are `handle.id ?? null`. It then returns `validateWorkflowConnection(...).reason ?? null` when the connection is not valid, and `null` when it is.

- [x] **Step 1: Write the failing tests.** In `step-registry.test.ts`:
  - **`every palette step connects Start to End and compiles`:**
    - Build `registry = buildStepRegistry([...new Set([...Object.keys(BASE_STEP_REGISTRY), ...Object.keys(CATEGORY_OVERRIDES)])].map((name) => ({ name })))`.
    - For each step in `getCategorizedSteps(registry).flatMap((c) => c.steps)`, make nodes `start`, `s` (the step, with `config: {}`) and `end`.
    - Wire `start.output` to `s`'s first non-control input, and `s`'s first non-control output to `end.input`.
    - Both edges must pass `validateWorkflowConnection(...).valid`. `compileWorkflowCanvas({ name: "t", description: "", nodes, edges })` must not throw.
    - Pass `step.type` as the expectation message, so a failure names the step.
  - **`hides steps whose outputs are control-only`:** the palette types exclude `branch`, `acp_stage`, `retry`, `cache_result`, `checkpoint` and `workflow_call`.
  - **`keeps hidden steps resolvable for saved canvases`:** `getStepMetadata("branch", registry)?.label` is `"Branch"`, and `getStepMetadata("retry", registry)?.outputs.length` is greater than 0.

  In `connection-validation.test.ts`:
  - **`refusedDragReason explains a drag between two outputs`:** both handles have `type: "source"`. Expect `"Connect an output to an input."`.
  - **`refusedDragReason orients a drag that starts on an input`:** the drag starts on a string input and is released on an `audio` output. Expect a reason containing "Port type mismatch".
  - **Missing target:** with `toHandle: null`, expect `null`.
- [x] **Step 2: Run the tests and see them fail.**
  - `bunx vitest run src/components/WorkflowEditor/__tests__/step-registry.test.ts src/components/WorkflowEditor/__tests__/connection-validation.test.ts`.
  - Expected: the palette test names `branch` or a control step, and `refusedDragReason` is not exported.
- [x] **Step 3: Implement.**
  - Add `PALETTE_HIDDEN_STEP_TYPES`, `isPaletteStep` and `refusedDragReason`.
  - Filter the palette with `isPaletteStep`.
  - On `<ReactFlow>`, add `onConnectEnd={(_, state) => { if (state.isValid !== false) return; const reason = refusedDragReason(state, nodes, stepRegistry); if (reason) message.warning(reason) }}`. Wrap it in `useCallback`.
  - Leave `handleConnect` unchanged.
- [x] **Step 4: Run the tests and see them pass.** Same command. Expected: all pass, including the rest of both files.
- [x] **Step 5: Commit.** Message: `fix(workflow-editor): offer only steps the canvas can save; say why a connection is refused (TASK-16535.2)`.

### Task 2: Step names match what the steps do (TASK-16535.9)

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/step-registry.ts`:
  - the `prompt` entry, around line 101;
  - `CATEGORY_OVERRIDES.prompt`, line 1144;
  - `PALETTE_HIDDEN_STEP_TYPES`.
- Modify: `apps/packages/ui/src/store/workflow-editor.ts`: `createDefaultStepData` (around line 317) and its caller in `addNode`.
- Modify: `apps/tldw-frontend/e2e/utils/page-objects/WorkflowEditorPage.ts` and `e2e/workflows/tier-3-automation/workflow-editor.spec.ts`, only where they name "LLM Prompt".
- Test: `__tests__/step-registry.test.ts` (including its `ALL_STEP_TYPES` table), `__tests__/NodePalette.test.tsx`, `apps/packages/ui/src/store/__tests__/workflow-editor.history.test.ts`

**Interfaces:**
- Consumes: `PALETTE_HIDDEN_STEP_TYPES` from Task 1. Add `"wait_for_approval"`, with the comment `// duplicates wait_for_human; the engine runs both the same way`.
- Produces: `createDefaultStepData(type: WorkflowStepType, registry: StepRegistry): WorkflowNodeData`.
  - The label is `getStepMetadata(type, registry)?.label ?? humanizeStepType(type)`.
  - The local `labels` map is deleted. Both callers pass the registry: `addNode` passes `get().stepRegistry`, and so does `newWorkflow`.
- Produces: `PromptStepData` in `types/workflow-editor.ts:259-268`, with config `{ template?: string }`. Its old keys are deleted; nothing reads them.
- Produces: `prompt` metadata:
  - label `Prompt Template`;
  - description `Fill in a text template from the inputs and earlier steps. It does not call a model.`;
  - category `text`;
  - `configSchema` of one field, `{ key: "template", type: "template-editor", label: "Template", required: true }`, matching the server's schema.
  - The ports stay as they are.

- [x] **Step 1: Write the failing tests.**
  - In `step-registry.test.ts`:
    - **`prompt is a text template, not an LLM call`:** check the label, the category `text` in both `BASE_STEP_REGISTRY` and the built registry, and that the only config key is `template`.
    - Move `"prompt"` from the `ai` list to the `text` list in `ALL_STEP_TYPES`.
    - **`wait_for_approval is not offered`:** it is missing from the palette but still resolves through `getStepMetadata`.
  - In `NodePalette.test.tsx`:
    - Replace both `Add LLM Prompt` expectations (lines 75 and 100) with `Add RAG Search`, and the expected `type: "prompt"` (line 79) with `type: "rag_search"`. Prompt Template now sits in Text, which starts collapsed.
    - **`searching llm lists the model-calling step first`:** set the store registry to `buildStepRegistry(Object.keys(CATEGORY_OVERRIDES).map((name) => ({ name })))`, type `llm` in the search box, and expect the first palette item's accessible name to be `Add LLM`.
  - In the store test, **`a new node takes its label from the step registry`:** for `prompt`, `tts` and `wait_for_human`, `addNode` gives the label `getStepMetadata(type, stepRegistry).label`. `prompt` is the case that fails today.
- [x] **Step 2: Run the tests and see them fail.** `bunx vitest run src/components/WorkflowEditor/__tests__/step-registry.test.ts src/components/WorkflowEditor/__tests__/NodePalette.test.tsx src/store/__tests__`.
- [x] **Step 3: Implement the interfaces above.**
- [x] **Step 4: Run the tests and see them pass.**
  - Also run `grep -rn "LLM Prompt" apps/packages/ui/src apps/tldw-frontend/e2e apps/tldw-frontend/pages`.
  - Expected: hits only in the two locale JSON files (`assets/locale/en/workflows.json`, `public/_locales/en/workflows.json`). Those keys are unused; leave them.
- [x] **Step 5: Commit.** Message: `fix(workflow-editor): name the template step for what it does; hide the duplicate approval step (TASK-16535.9)`.

### Task 3: Close TASK-15570.1, then verify and open PR A

- [x] **Step 1: Close TASK-15570.1.** Run `task edit TASK-15570.1 -s Done --check-dod 3 --append-notes "2026-12-17: closed during the Workflows burn-down. Fixed by #3516 (merged 2026-11-21); DoD #3 needs no documentation, since pool retirement is internal."`
- [x] **Step 2: Run the checks.** Run the editor tests, typecheck and lint the changed files. Expected: all green, with no new lint findings.
- [x] **Step 3: Run the e2e spec (.9 AC#5).**
  - Start the stack.
  - Run `cd apps/tldw-frontend && npx playwright test e2e/workflows/tier-3-automation/workflow-editor.spec.ts --reporter=line`. Expected: pass.
- [x] **Step 4: Live check of refused drags.**
  - Drag a TTS step's audio output onto a RAG Search query input. Expected: a warning toast with the type-mismatch reason.
  - Drag an output onto another output. Expected: "Connect an output to an input."
- [x] **Results (2026-12-17).**
  - Tasks 1 and 2 passed task review: commits 9d47ca75d4 and 63659a7f46, then 32422b540f.
  - **Editor tests:** 83 files and 884 tests pass. The typecheck shows only the 69 known errors, none in changed files. Lint passes with the repo's suppressions.
  - **E2e:** `workflow-editor.spec.ts` passes 9 of 9 against a local stack (API on 18800, web on 18880).
  - **Live refused drags:**
    - TTS audio output onto RAG Search's query input shows `Port type mismatch: "Audio" outputs audio, but "Query" expects string.`
    - Output onto output shows `Connect an output to an input.`
    - Neither drag creates an edge.
  - **Clean range review:** "with fixes". Its one Important item was this record. Its stale-comment notes are fixed.
  - **Follow-ups recorded:**
    - `prompt` and `template_render` both render templates; the server's descriptions should tell them apart.
    - Click-to-connect refusals stay silent (`onClickConnectEnd` has no `toHandle`); this belongs with keyboard connection, TASK-16535.21.
- [x] **Step 5: Commit, review, open.**
  - Commit this plan and the backlog edit.
  - Run the clean-subagent review (`superpowers:requesting-code-review`) on the branch range.
  - Push, open the PR to `dev`, and arm it.

## PR B: editor shell (branch `fix/workflow-editor-status-and-errors`)

### Task 4: Plain-language status and fewer duplicate controls (TASK-16535.15)

**Files:**
- Modify: `WorkflowEditor.tsx`:
  - status strip, lines 249-266 and 487-534;
  - More menu items, lines 221-232;
  - status bar, lines 586-601;
  - a new module-level `RUN_STATUS_LABELS` map.
- Modify: `ExecutionPanel.tsx`:
  - the start button text, around line 234;
  - the `Server run:` paragraph (line 312), deleted;
  - the empty-state copy at line 404.
- Modify: `nodes/WorkflowNode.tsx`: the type badge, lines 179-184.
- Modify: `store/workflow-editor.ts`: the connectivity warnings in `validate`.
- Modify: `apps/tldw-frontend/e2e/utils/page-objects/WorkflowEditorPage.ts`: delete the unused `importMenuItem` and `exportMenuItem` getters.
- Test:
  - `__tests__/WorkflowEditor.responsive.test.tsx`, which asserts "Step types ready" (line 95), "Step types loading" (line 115) and "Validation clear" (line 136);
  - `__tests__/WorkflowEditor.server-integration.test.tsx`, whose `{ name: "Run" }` lookups at lines 74, 75 and 108 become `"Start run"`;
  - a new `nodes/__tests__/WorkflowNode.test.tsx`;
  - the store tests.

**Interfaces:**
- Produces: `RUN_STATUS_LABELS: Record<WorkflowRunStatus, string>`, with these values:

  | Status | Label |
  |---|---|
  | `idle` | `Not run` |
  | `queued` | `Queued` |
  | `running` | `Running` |
  | `paused` | `Paused` |
  | `waiting_human` | `Waiting for approval` |
  | `waiting_approval` | `Waiting for approval` |
  | `completed` | `Completed` |
  | `failed` | `Failed` |
  | `cancelled` | `Cancelled` |

- [x] **Step 1: Write the failing tests.**
  - In `WorkflowEditor.responsive.test.tsx`:
    - **Waiting status in words:** with store `status: "waiting_human"`, the summary contains `Run waiting for approval`, and `document.body` does not contain `waiting_human`.
    - **Idle status hidden:** with `status: "idle"`, `within(summary).queryByText(/^Run /)` is null. The strip's own `Run` button doesn't match, because it has no trailing space.
    - **Step-types pill:** with `ready`, no step-types text shows. With `loading` it reads `Loading step types…`. With `error` it still reads `Step types unavailable`. This replaces the expectations at lines 95 and 115.
    - **No issues:** the validation pill reads `No issues found`, replacing `Validation clear`.
    - **More menu:** after `More actions` opens, the menu has no `Import` or `Export` item. The strip's `Import workflow` and `Export workflow` buttons stay.
  - In the store tests, **`a blank workflow has no warnings`:** after `newWorkflow()` and `validate()`, `issues` is `[]`. Start, Log and End with no edges still warn.
  - In `WorkflowNode.test.tsx`, rendered inside `ReactFlowProvider`:
    - With `data { label: "Log", stepType: "log" }`, `getAllByText(/^log$/i)` has length 1.
    - With `label: "Greet"`, both `Greet` and the badge `Log` render.
  - In `ExecutionPanel`'s design-system test:
    - The start button reads `Start run`.
    - With a `runId`, the id appears exactly once.
    - The empty state reads `Select Start run to run the workflow.`
- [x] **Step 2: Run the tests and see them fail.** Run the editor tests.
- [x] **Step 3: Implement.**
  - **Strip:**
    - The step-types pill renders only for `loading` and `error`.
    - The validation pill reads `No issues found` when clear.
    - The run pill shows `Run ${RUN_STATUS_LABELS[status].toLowerCase()}` and is hidden when idle.
    - The strip's `Run` button stays (aria-label `Open run panel`).
  - **Status bar:** shows `RUN_STATUS_LABELS[status]`.
  - **More menu:** remove Import and Export.
  - **Run panel:**
    - The start button becomes `Start run`.
    - Delete the `Server run:` paragraph.
    - Use the new empty-state copy.
  - **`validate()`:** skip both connectivity warnings when every node is `start` or `end`.
  - **Node badge:** render the badge only when the metadata label differs from `data.label`, ignoring case and surrounding spaces.
- [x] **Step 4: Run the tests and see them pass.** Run the editor tests.
- [x] **Step 5: Commit.** Message: `fix(workflow-editor): plain-language statuses, one Import/Export, no duplicate run id (TASK-16535.15)`.

### Task 5: Errors point at the step and field (TASK-16535.7)

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/schema-utils.ts`. Add three exports, moved out of `NodeConfigPanel.tsx` (lines 72-103 and 218-222).
- Modify: `NodeConfigPanel.tsx`: use the new helpers, and mark fields that have errors.
- Modify: `store/workflow-editor.ts`:
  - `validate` reports required-field errors;
  - `addNode`, and the action that stores loaded step schemas, seed required defaults;
  - `selectNode` also sets `node.selected`;
  - new state `saveErrorStepIds` in `initialExecutionState`, and its setter.
- Modify: `services/workflow-editor-definition.ts`: add `nameStepsInMessage`.
- Modify: `hooks/useWorkflowEditorApi.ts`: `save` names the failing steps, and a failed save's error clears once the canvas changes.
- Modify: `WorkflowEditor.tsx`:
  - the issues popover;
  - the error banner's "Show" buttons;
  - `focusStep`.
- Modify: `nodes/WorkflowNode.tsx`: the error ring and the first error message.
- Test:
  - a new `__tests__/NodeConfigPanel.field-errors.test.tsx`, without the existing file's `Form.Item` mock;
  - `__tests__/WorkflowEditor.responsive.test.tsx`;
  - `services/__tests__/workflow-editor-definition.test.ts`;
  - `hooks/__tests__/useWorkflowEditorApi.test.ts`;
  - the store tests;
  - `nodes/__tests__/WorkflowNode.test.tsx`.

**Interfaces:**
- Produces, from `schema-utils.ts`:
  - `resolveStepConfigFields(metadata: StepTypeMetadata | undefined, serverSchema: WorkflowStepSchema | undefined): ConfigFieldSchema[]`. This is today's `configFields` logic, without the dynamic options.
  - `isConfigFieldVisible(field: ConfigFieldSchema, config: Record<string, unknown>): boolean`.
  - `isEmptyConfigValue(value: unknown): boolean`. True for `undefined`, `null`, a string that is empty after trimming, and `[]`.
- Produces: required-field issues from `validate()`.
  - Only the server schema's required keys count: `stepSchemas[type]?.required ?? []`.
  - Each key is looked up among the resolved fields, which provide its label and `showWhen`.
  - An issue is raised when the field is visible and `isEmptyConfigValue(config[key])`.
  - Shape: `{ id: \`required-${nodeId}-${key}\`, nodeId, field: key, severity: "error", message: \`${node.data.label}: ${field.label} is required\` }`.
  - Save stays enabled, because the server remains authoritative.
- Produces: `withRequiredDefaults(config: Record<string, unknown>, schema: WorkflowStepSchema | undefined): Record<string, unknown>` in `schema-utils.ts`.
  - It sets `config[key] = default` for each server-required key that is empty and whose schema property has a `default`.
  - It returns the same object when nothing changes.
  - `addNode` applies it. The schema-load action applies it to every existing node, so nodes added before the schemas arrived get their defaults too. This fixes Delay's `milliseconds`.
  - `WorkflowEditor`'s validate effect also depends on `stepSchemas`.
- Produces: a `ponytail:` comment at the required check, saying that alternative keys (`input_path`, `image_uri`) are not understood and that the schema would need `anyOf` for that.
- Produces: `nameStepsInMessage(text: string, nodes: WorkflowNode[]): { message: string; stepIds: string[] }`.
  - Each `'<node id>'` or `"<node id>"` that matches a canvas node becomes `"<node label>"`.
  - `stepIds` lists the matched ids in order of appearance, without duplicates.
  - Matching is literal, with `split(quotedId).join(quotedLabel)`. Ids from reopened or imported canvases are arbitrary, so never use `new RegExp(id)` or `String.replace` with the label (`$&` in a label would expand).
- Produces: store state `saveErrorStepIds: string[]`, initially `[]`, and `setSaveErrorStepIds(ids: string[]): void`.
  - The field sits in `initialExecutionState`, so `loadWorkflow`, `clearCanvas` and `newWorkflow` reset it.
- Produces: a hook helper, `showError(message: string | null, stepIds: string[] = [])`. Every place the hook sets or clears `error` goes through it, so the rings live exactly as long as the banner:
  - it calls `setError` and the store's `setSaveErrorStepIds` together;
  - `perform()`'s `setError(null)` becomes `showError(null)`, which also resets the `failedSaveKey` ref;
  - the mount effect calls `showError(null)`.
- Produces: `save`'s catch names the steps in every save error, not only preflight's.
  - It runs the message through `nameStepsInMessage`.
  - The ids are the union of the matched ids and each preflight issue's non-null `step_id`, limited to ids on the canvas.
- Produces: the hook clears a failed save's error.
  - In `save`'s catch, it records `contentKey(state)` in a `failedSaveKey` ref, then rethrows.
  - `contentKey` is local to the hook: `JSON.stringify` of the name, the description, each node's `id` and `data`, and each edge's `source`, `sourceHandle`, `target` and `targetHandle`. It leaves out positions, so moving the failing node does not clear its error.
  - In the existing store subscription, when the ref is set and `nodes`, `edges`, `workflowName` or `workflowDescription` changed, it compares `contentKey(state)` with the ref. If they differ, it calls `showError(null)`.
- Produces: `selectNode(nodeId, addToSelection)` also sets `node.selected`.
  - The flag is true for `nodeId`, kept for other nodes when `addToSelection` is set, and false otherwise. The canvas then shows the selection.
  - The change is in the store, since `selectNode` has no other callers.
- Produces: `focusStep(nodeId: string)` in `WorkflowEditor.tsx`. It calls `selectNode(nodeId)`, which also sets `sidebarPanel: "config"`, and on mobile opens the panels drawer.
- Produces: what `WorkflowNode` shows.
  - A node with an error issue gets a `ring-danger` ring and the issue's message.
  - A node whose id is in `saveErrorStepIds` gets the ring, and the banner carries the message.
  - It reads the store through primitive selectors (`issues.find((i) => i.nodeId === id && i.severity === "error")?.message` and `saveErrorStepIds.includes(id)`), so a validate does not re-render every node.

- [x] **Step 1: Write the failing tests.**
  - **Store:**
    - With `stepSchemas.log = { type: "object", properties: { message: { type: "string" } }, required: ["message"] }`, add a `log` node and run `validate()`. The issue `required-<id>-message` has severity `error`. After `updateNode(id, { config: { message: "hi" } })` and another `validate()`, it is gone.
    - The same schema with a field whose `showWhen` is not met produces no issue.
    - A required key with no resolved field, or a registry-only `required: true` field (rag_search `Collection` with no server schema), produces no issue.
    - With `stepSchemas.delay` as on the server, a new Delay node has `config.milliseconds === 1000`.
    - A Delay node added before the schemas load gets `milliseconds` 1000 once they do.
    - `selectNode(id)` leaves only that node with `selected: true`.
  - **Definition:** `nameStepsInMessage("Invalid config for step 'node-1-abc': missing required field 'message'", [{ id: "node-1-abc", data: { label: "Log" } }])` returns the message `Invalid config for step "Log": missing required field 'message'` and `stepIds: ["node-1-abc"]`.
  - **Hook:**
    - Mock the preflight to return `{ valid: false, errors: [{ code: "definition_invalid", message: "Invalid config for step 'n1': …", step_id: null }] }`.
    - After `save()`, `error` contains `"Log"` and not `'n1'`, and the store's `saveErrorStepIds` is `["n1"]`.
    - Setting `selected: true` on that node keeps the error.
    - `updateNode("n1", { config: { message: "x" } })` clears it.
    - Moving the node (a position change) keeps the error.
    - Fixing `workflowName` after a "name" error also clears it.
    - A later successful save, a `list()` call, or a remount clears both `error` and `saveErrorStepIds`.
    - An id containing regex characters and a label containing `$&` are both handled literally.
  - **NodeConfigPanel (new file):** with a selected `log` node, the server schema above and `validate()` run, the Message field shows `Log: Message is required`, and its form item has the class `ant-form-item-has-error`.
  - **WorkflowEditor:**
    - The validation button opens a list of the issue messages, on a click and on Enter.
    - Its `Show step` button sets `selectedNodeIds` to `[id]` and `sidebarPanel` to `config`.
    - The banner for a failed save shows `Show "Log"`, which does the same.
  - **WorkflowNode:** a node with an error issue has the class `ring-danger` and shows the message. A node whose id is in `saveErrorStepIds` has the ring.
- [x] **Step 2: Run the tests and see them fail.** Run the editor tests.
- [x] **Step 3: Implement the interfaces above.**
  - `NodeConfigPanel` passes `validateStatus="error"` and `help` to each field's `Form.Item` through a single helper, `fieldIssueProps(field.key)`.
  - The issues `Tooltip` becomes an antd `Popover` with `trigger="click"`.
- [x] **Step 4: Run the tests and see them pass.** Run the editor tests.
- [x] **Step 5: Commit.** Message: `fix(workflow-editor): flag empty required fields, name and show the failing step (TASK-16535.7)`.

### Task 6: Unsaved work is never lost silently (TASK-16535.1)

**Files:**
- Modify: `WorkflowEditor.tsx`:
  - add a `beforeunload` effect;
  - replace the `confirm()` calls at lines 213, 240 and 538 with `useConfirmDanger()`;
  - add an unsaved-work guard to `handleImport`.
- Test:
  - a new `__tests__/WorkflowEditor.unsaved.test.tsx`;
  - `__tests__/WorkflowEditor.server-integration.test.tsx`, whose "reopens the acknowledged server version" test spies on `window.confirm` (line 155); it must click the dialog's `Discard and open` button instead;
  - `hooks/__tests__/useWorkflowEditorApi.test.ts`.

**Interfaces:**
- Consumes: `useConfirmDanger()`, which returns `(options: { title?, content, okText?, cancelText?, danger? }) => Promise<boolean>`.
- Produces: confirmation dialogs with this copy. Each body is `Your unsaved changes will be lost.`

  | Action | Title | OK button |
  |---|---|---|
  | Import | `Replace the current workflow?` | `Replace` |
  | New | `Start a new workflow?` | `Discard changes` |
  | Clear | `Clear the canvas?` | `Clear` |
  | Open saved | `Discard unsaved changes?` | `Discard and open` |

- [x] **Step 1: Write the failing tests.**
  - **`asks before leaving only with unsaved changes`:**
    - With store `isDirty: true`, `window.dispatchEvent(new Event("beforeunload", { cancelable: true }))` returns `false`.
    - With `isDirty: false`, it returns `true`.
    - After a successful save it returns `true`.
  - **`import asks before replacing unsaved changes`:**
    - With `isDirty: true`, clicking `Import workflow` opens `Replace the current workflow?`.
    - `Cancel` leaves the canvas unchanged and never calls `document.createElement("input")`; spy on it to check.
  - **New, Clear and Open saved:** a `window.confirm` spy is never called, and the dialog titles appear.
  - **Hook, `remounting keeps an unsaved draft`:** with store `nodes: [start, log, end]` and `isDirty: true`, mount `useWorkflowEditorApi()`, unmount it and mount it again. The node ids are unchanged.
- [x] **Step 2: Run the tests and see them fail.** The draft test may already pass, because it pins current behaviour. The others fail.
- [x] **Step 3: Implement.**
  - While `hasUnsavedChanges`, add a `beforeunload` listener that calls `event.preventDefault()` and sets `event.returnValue = ""`.
  - Wire the dialogs from the table above.
- [x] **Step 4: Run the tests and see them pass.** Run the editor tests.
- [x] **Step 5: Commit.** Message: `fix(workflow-editor): ask before unsaved work is discarded (TASK-16535.1)`.
- [x] **Step 6: Verify PR B.**
  - Run the editor tests, typecheck and lint.
  - With the stack running, run the e2e spec from Task 3 Step 3. Expected: pass, with no test hanging on a leave prompt.
  - Live:
    - Edit the canvas and reload. Chrome shows its leave prompt.
    - A new Delay step saves without an edit.
    - A Human Approval step with no assignee is flagged before Save.
    - A save the server rejects names the step and offers `Show "<label>"`.
- [x] **Results (2026-12-17/18).**
  - Tasks 4, 5 and 6 passed task review: 27935ed8ec; 9bb233785c and its fix round 919b83c1cf; 8928619e3f and 436912b1b1. ExecutionPanel's reset confirm was converted too, because the Global Constraints rule out `window.confirm`.
  - **Clear Canvas copy:** "This removes every step from the canvas." (9d799b42cc). The old body warned about unsaved changes even on a saved canvas, and `clearCanvas` removes Start and End too.
  - **Whole-branch review (opus):** "with fixes". Its one Important item was in the schema-default seeding:
    - Step types loading after a reopen wrote `translate.target_lang` into the saved canvas, so Run refused with "Save the current workflow".
    - After Open saved, the editor raised a false "Target Lang is required".
    - That item and six Minors were fixed in 4e3a89589b, and the scoped re-review addressed all of them.
    - Parked as follow-ups:
      - quoted ids are matched anywhere in a server message;
      - an imported Delay without `milliseconds` passes the client check;
      - on mobile, the Run drawer hides the save banner;
      - two step-id fallbacks remain in `workflow-editor-definition.ts`.
  - **Editor tests:** 87 files and 936 tests pass, and the entry-shell test passes 63/63. The typecheck shows only the 69 known errors, none in changed files. Lint is clean, `run_local_ci --fast` passes, and `check-shared-hooks` reports 6987 files with 0 failures.
  - **E2e:** `workflow-editor.spec.ts` passes 9 of 9.
  - **Live:**
    - Leave prompt: a clean reload shows no dialog; a dirty reload shows `beforeunload`.
    - A new Delay saves with no edits.
    - Human Approval is flagged "Assigned To User Id is required".
    - The issues list opens under its button.
    - A server-rejected save shows `Invalid config for step "Log": missing required field 'message'` and `Show "Log"`, which selects Log and keeps the banner.
    - A Translate workflow saved without `target_lang` shows no errors after Open saved and after a reload, and Run submits. Against 9d799b42cc the same check showed "1 error" and Run refused.
- [x] **Step 7: Review, open, arm.** Run the clean-subagent review, then push, open the PR and arm it.

## PR C: canvas accessibility (branch `fix/workflow-editor-canvas-a11y`)

### Task 7: Focus, names, contrast and title (TASK-16535.13)

**Files:**
- Modify: `WorkflowCanvas.tsx`:
  - `labelEdges`;
  - the `<ReactFlow>` `style`, cast with `as React.CSSProperties`;
  - the focus classes.
- Modify: `nodes/WorkflowNode.tsx`: visible output labels when a node has more than one output.
- Modify: `WorkflowEditor.tsx`: `<h1 className="sr-only">Workflow Editor</h1>` as the first child of the root, matching the page title.
- Modify: `apps/tldw-frontend/pages/workflow-editor.tsx`: add `<Head><title>{getRouteDocumentTitle("/workflow-editor") ?? "Workflow Editor | tldw"}</title></Head>`, as `pages/settings/index.tsx` does.
- Test: a new `__tests__/WorkflowCanvas.labels.test.ts` (pure functions) and `nodes/__tests__/WorkflowNode.test.tsx`.

**Interfaces:**
- Produces: `labelEdges(edges: WorkflowEdge[], nodes: WorkflowNode[]): WorkflowEdge[]`.
  - Each edge gets `ariaLabel: \`Connection from ${sourceLabel} to ${targetLabel}\``. When a node is missing, its id is used instead.
  - `WorkflowCanvas` passes `useMemo(() => labelEdges(edges, nodes), [edges, nodes])` to `<ReactFlow edges>`.
- `style` on `<ReactFlow>`:

  | Variable | Value |
  |---|---|
  | `--xy-controls-button-background-color` | `rgb(var(--color-surface))` |
  | `--xy-controls-button-background-color-hover` | `rgb(var(--color-surface-2))` |
  | `--xy-controls-button-color` | `rgb(var(--color-text))` |
  | `--xy-controls-button-color-hover` | `rgb(var(--color-text))` |
  | `--xy-controls-button-border-color` | `rgb(var(--color-border))` |

- Focus classes on `<ReactFlow className>`:
  - Nodes: `[&_.react-flow__node:focus-visible]:!outline [&_.react-flow__node:focus-visible]:!outline-2 [&_.react-flow__node:focus-visible]:!outline-offset-2 [&_.react-flow__node:focus-visible]:!outline-primary`.
  - Edges: `[&_.react-flow__edge:focus-visible_.react-flow__edge-path]:!stroke-primary [&_.react-flow__edge:focus-visible_.react-flow__edge-path]:!stroke-[3px]`.
- Output labels:
  - **When:** only when a node has more than one output.
  - **Text:** the port label, in `text-[11px] text-text-muted whitespace-nowrap pointer-events-none`. Without `whitespace-nowrap`, the narrow box at `left: 100%` wraps one word per line. Screen readers read it too: no `aria-hidden` and no aria on the handles.
  - **Position:** absolutely positioned just outside the node's right edge, at the handle's `top`, raised above the handle, so the edge line runs below the text and clear of the header.

- [x] **Step 1: Write the failing tests.**
  - **`labelEdges names both ends by label`:** with nodes Start and Log, the edge's `ariaLabel` is `Connection from Start to Log`.
  - **`WorkflowNode.test.tsx`:**
    - A `wait_for_human` node renders visible `Approved` and `Rejected` text.
    - A `log` node renders no output label text.
- [x] **Step 2: Run the tests and see them fail.**
- [x] **Step 3: Implement the interfaces above.**
- [x] **Step 4: Run the tests and see them pass.** Then run the editor tests, typecheck and lint.
- [x] **Step 5: Live check.** Use a Playwright script against the stack, in both themes:
  - A focused node has a solid outline.
  - A zoom button's background and icon colours reach 3:1 contrast.
  - The Human Approval labels are legible and clear of the edges.
  - `document.title` is `Workflow Editor | tldw`, and the page has exactly one `h1`.
  - Then run `cd apps/tldw-frontend && npx playwright test e2e/smoke/stage4-axe-high-risk-routes.spec.ts -g "Workflow Editor" --reporter=line`.
  - Expected: pass. If something on this page fails, fix it in this task.
- [x] **Results (2026-12-18).**
  - Task 7 passed task review in f610511a31, with fix round d6e0d44405.
  - **Plan defect, found live:** Tailwind turns every `_` in an arbitrary variant into a space. So `[&_.react-flow__node:focus-visible]` never matched, and xyflow's `outline: none` won. The classes now escape `\_\_` inside a `String.raw` constant, and a unit guard fails on any unescaped `__`.
  - **Edge labels:** `labelEdges` memoises on a label signature, so a drag keeps edge identity.
  - **Whole-branch review (opus) came back "with fixes"; the fixes are in 796ea21bec and a scoped re-review addressed all of them:**
    - **Focus vs selection.** The focus ring matched the selection ring, and Delete acts on the selection, not focus. Focus is now `outline-dashed` with offset 4.
    - **Rejected output.** The new visible "Rejected" label promised routing that the linear compiler ignores: it ignores `sourceHandle`, so a step wired from Rejected ran after an approval. Both the drag and compile now refuse it: "A rejection stops the run. Connect the next step from Approved."
    - **Minors.** A Log-node test that could not fail. Edge names now fall back to `stepLabel`, so a blank label no longer shows an id. The output labels gain an `sr-only` "Output " prefix. A route-title test row was added.
  - **Parked:** edge names do not say which output an edge leaves.
  - **Checks:**
    - The editor tests pass: 88 files, 946 tests, with no update-depth warnings.
    - The entry-shell test passes 63/63.
    - The UI typecheck has only the 69 known errors, none in changed files. The tldw-frontend typecheck has 0 errors.
    - `run_local_ci --fast` passes, and `check-shared-hooks` reports 6988 files with 0 failures.
    - In `core-route-titles.test.tsx`, the new row passes. The Media Analysis row fails the same way before this change, so it is pre-existing.
  - **E2e:** `workflow-editor.spec.ts` passes 9/9, and the axe spec passes with `-g "Workflow Editor"`.
  - **Live, in both themes:**
    - Title and headings: the title is `Workflow Editor | tldw`, and the page has one `h1`.
    - Edge names: "Connection from Start to Human Approval" and "… to End".
    - Output labels: Approved and Rejected sit just outside the node, above their handles. Their text contrast is 5.35 in light and 9.69 in dark.
    - Zoom icons: contrast is 15.8 in light and 14.36 in dark.
    - Focus ring: a focused node shows `dashed 2px` primary at offset 4px, distinct from the selected node's solid ring.
    - Rejected drag: dragging from Rejected is refused with the message above, and no edge is created.
- [x] **Step 6: Commit, review, open, arm.** Message: `fix(workflow-editor): canvas focus ring, edge names, output labels, control contrast, page title (TASK-16535.13)`.

## Close-out (after #5856 and each PR merge)

Do this in a small PR to `dev`:
- For each merged PR's TASK-16535 tasks: tick the ACs, add a final summary naming the PR, and set the status to Done.
- Record two interpretations:
  - **.15 AC#3 ("one Run action"):** the strip's `Run` opens the panel, and only `Start run` starts a run.
  - **.7 AC#3:** server-side errors name and ring their step, while only client-side issues mark the field.
- Correct the audit doc's axe line: the package is installed; the audit simply didn't run it.
