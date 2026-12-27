# Workflow Editor review follow-ups (TASK-16535.22 to .26) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the five review follow-ups filed against #5861's Workflow Editor changes: Template Render renders with the same run context as Prompt Template, accurate descriptions for both, step names instead of ids in messages, required defaults on import, the two store modules out of `components/`, and the run panel's deprecated Timeline API.

**Architecture:** Frontend changes in `apps/packages/ui/src` plus two server description strings. The branch starts at #5861's head (`1631cc09a7`), because every file it changes, except the registry strings, exists only there. Task 1 moves `step-registry.ts` and `schema-utils.ts` to `src/services/workflow-editor/`, which lets Task 4 use the registry from `services/workflow-editor-definition.ts` without a new boundary exception.

**Tech Stack:** React 18, zustand, antd 6.2.1, vitest, ESLint 9 with a suppressions file; FastAPI, pytest.

**Spec:** the five backlog tasks, TASK-16535.22 to TASK-16535.26, and their parent audit `Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md` (both on the `chore/workflow-editor-quick-wins-closeout` branch, #5920).

**Reviewed:** 2026-12-21 by a clean opus reviewer (Not ready: 1 Blocker, 3 Important, 9 Minor); this revision applies all of them. Re-review (sonnet, scoped): Ready with fixes, 4 Minor, applied. Reviews: `.superpowers/sdd/plan-review-editor-followups.md`, `plan-rereview-editor-followups.md`.

## Global Constraints

- Branch `fix/workflow-editor-review-followups` from `1631cc09a7`; the PR targets `dev`.
- No new `eslint-disable` and no new entry in `apps/tldw-frontend/eslint-suppressions.packages-ui.json`. `lint:ui` must pass (`cd apps/tldw-frontend && bun run lint:ui`).
- UI type check: no new errors over the branch's baseline (record the count before Task 1).
- `Helper_Scripts/ci/test_quality_triage.py --enforce`: no new offense in a changed file.
- Dev PR CI runs sanity checks only (ADR-106): local runs are the evidence.
- Backlog edits only with backlog-py, on the #5920 branch, where the tasks live.

## Corrections to the tasks' premises (verified 2026-12-21)

1. **TASK-16535.22.** The task says one step sees earlier steps' output and the other only the run inputs. Through the real engine (`WorkflowEngine.start_run`, SQLite, inputs `{"topic": "autumn"}`, `s1` = prompt `first-{{ inputs.topic }}`), each reference renders the same in both steps when it is the only one in the template: `inputs.topic`, `prev.text`, `last.text` and `s1.text` (an earlier step by id). But a template_render template that mixes `prev` with any other reference comes out raw, and the step still reports success: `<{{ inputs.topic }}|{{ prev.text }}|{{ s1.text }}>` renders to `<autumn|first-autumn|first-autumn>` in prompt and is returned unchanged by template_render. Cause: the engine pre-renders config with a context that has no `prev` (`engine.py:879` against `:2042`), Jinja's default `Undefined` raises, and `safe_render` returns the raw string; the adapter then renders with only the bare input names, `variables` and `prev` (`adapters/text/transform.py:232-233`), where `inputs.topic` and `s1.text` raise. A `template_file` template is read after the pre-render, so it never sees `inputs.*` or earlier steps. The fix (Task 3) makes template_render render with the run context, as prompt does; then both descriptions can truthfully say the same thing, and template_render's names its one difference, the file. Its advertised `strict` and `autoescape` options are never applied; that, the missing `template_file` and Template fields, and silent raw output on a failed render go to a follow-up task. AC #1 and #2 are amended to match (Task 6).
2. **TASK-16535.25.** The task names two `eslint-disable` lines. One is inline (`store/workflow-editor.ts:59`, schema-utils). The other, the step-registry import (ESLint reports it at `52:1`), is frozen in the suppressions file (`"packages/ui/src/store/workflow-editor.ts": {"no-restricted-imports": {"count": 1}}`). The move removes both; the suppressions file loses that entry and its `schema-utils.ts` key moves to the new path.

## Review Focus

1. A template that mixes `prev`, `inputs.*` and an earlier step's output must render in both template steps, inline and from a file (pinned in Task 3).
2. A server message that quotes a step id after something other than "step" (for example "unknown field 'message'" next to a step whose id is `message`) must keep the quoted word and ring no step.
3. A reopened definition whose steps have no `name` must stay clean (not dirty) and runnable: the label fallback must not change `savedCanvasKey`.
4. Importing a canvas while step types are still loading must still get its defaults when they arrive (the existing `loadStepTypes` path), and must not get them twice.
5. Moving the modules must not break a dynamic import, a `vi.mock` path or the `components/WorkflowEditor/index.ts` re-exports (checked: no `vi.mock` of either path exists).
6. A connection from a single-output step must keep today's name; only multi-output steps gain the output name.

---

### Task 1: Move step-registry and schema-utils to services (TASK-16535.25)

**Files:**
- Move: `apps/packages/ui/src/components/WorkflowEditor/step-registry.ts` → `apps/packages/ui/src/services/workflow-editor/step-registry.ts`
- Move: `apps/packages/ui/src/components/WorkflowEditor/schema-utils.ts` → `apps/packages/ui/src/services/workflow-editor/schema-utils.ts`
- Modify: every importer (components `index.ts`, `WorkflowCanvas.tsx`, `connection-validation.ts`, `NodeConfigPanel.tsx`, `NodePalette.tsx`, `nodes/WorkflowNode.tsx`, `store/workflow-editor.ts`, and the tests under `components/WorkflowEditor/__tests__` and `store/__tests__`)
- Modify: `apps/tldw-frontend/eslint-suppressions.packages-ui.json`

**Interfaces:**
- Produces: `@/services/workflow-editor/step-registry` and `@/services/workflow-editor/schema-utils`, same exports as today. Task 4 imports `getStepMetadata` from the first into `services/workflow-editor-definition.ts`.

- [ ] **Step 1: Record baselines.** Run `bunx vitest run src/components/WorkflowEditor src/store/__tests__/workflow-editor src/services/__tests__/workflow-editor src/hooks/__tests__/useWorkflowEditorApi` in `apps/packages/ui`. Expected: 20 files, 234 tests pass (measured 2026-12-21). Record the UI type-check error count (`bun run typecheck` in `apps/packages/ui`; 69 on base, none in Workflow Editor files).
- [ ] **Step 2: RED.** Delete the inline disable at `store/workflow-editor.ts:59` and the store's `no-restricted-imports` entry from the suppressions file, then run `lint:ui`. Expected: FAIL, exactly two `no-restricted-imports` errors in `store/workflow-editor.ts` (the two `@/components/WorkflowEditor/...` imports, reported at 52:1 and 59:1).
- [ ] **Step 3: Move.** `git mv` both files; rewrite every import to the `@/services/workflow-editor/...` alias (relative `./step-registry` stays inside the new folder for `schema-utils.ts`); rename the suppressions key `packages/ui/src/components/WorkflowEditor/schema-utils.ts` to the new path, same count.
- [ ] **Step 4: GREEN.** `lint:ui` passes; `git grep -n "components/WorkflowEditor/\(step-registry\|schema-utils\)" apps` prints nothing; the Step 1 test command still passes 234; type check at baseline; `node scripts/check-shared-hooks.mjs` and `bun scripts/check-ui-import-cycles.mjs` (in `apps/tldw-frontend`, as frontend-required runs them) pass.
- [ ] **Step 5: Commit** `refactor(workflow-editor): move step-registry and schema-utils to services (TASK-16535.25)`.

### Task 2: Run panel Timeline uses items.icon and items.content (TASK-16535.26)

**Files:**
- Modify: `apps/packages/ui/src/components/WorkflowEditor/ExecutionPanel.tsx` (the `timelineItems` map, about line 175)
- Test: `apps/packages/ui/src/components/WorkflowEditor/__tests__/ExecutionPanel.timeline.test.tsx` (new; setup as in `ExecutionPanel.elapsed.test.tsx`)

- [ ] **Step 1: Write the failing test** `it("shows each step's status without antd Timeline deprecation warnings")`: spy on `console.error` and `console.warn`; set one step node with `nodeStates[id] = { nodeId: id, status: "success", durationMs: 1200 }` (`StepExecutionStatus` is `"success"`; `nodeId` is required); render `<ExecutionPanel />`; expect the step's label button and "1.20s" on screen; expect no spy call whose joined arguments contain `[antd: Timeline]`.
- [ ] **Step 2: Run it.** Expected: FAIL on the warning assertion (antd's text: "`items.dot` is deprecated. Please use `items.icon` instead.").
- [ ] **Step 3: Rename** `dot:` to `icon:` and `children:` to `content:` in the items map.
- [ ] **Step 4: Run it, then the Step 1 suite command.** Expected: PASS; `grep -c "antd: Timeline"` on the suite log is 0 (base: about 148 lines; antd resets its dedupe under `NODE_ENV=test`, so every item warns).
- [ ] **Step 5: Commit** `fix(workflow-editor): use the antd 6 Timeline item fields (TASK-16535.26)`.

### Task 3: Template Render reads the run context; both descriptions say what they read (TASK-16535.22)

**Files:**
- Modify: `tldw_Server_API/app/core/Workflows/adapters/text/transform.py:232-233` (the render context)
- Modify: `tldw_Server_API/app/core/Workflows/registry.py:26` and `:93`
- Modify: `apps/packages/ui/src/services/workflow-editor/step-registry.ts` (`BASE_STEP_REGISTRY.prompt.description`)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/NodePalette.tsx:166` (the item's `Tooltip`: `trigger={["hover", "focus"]}`, so keyboard users see the description too)
- Test: `tldw_Server_API/tests/Workflows/test_engine_template_steps_read_the_run_context.py` (new; the `test_engine_*` name puts it in the `product-workflows-engine` shard, `check_shard_coverage.is_covered` true)
- Test: `tldw_Server_API/tests/Workflows/adapters/test_text_adapters.py` (`TestTemplateRenderAdapter`)
- Test: `apps/packages/ui/src/components/WorkflowEditor/__tests__/NodePalette.test.tsx`

Exact copy:
- prompt: `Fill in a text template from the run inputs and earlier steps' outputs. It does not call a model.`
- template_render: `Fill in a template from the run inputs and earlier steps' outputs, as Prompt Template does; it can also load the template from a file (template_file). It does not call a model.`

- [ ] **Step 1: Write the failing server tests.**
  - `test_template_step_descriptions_say_what_they_read`: from `StepTypeRegistry().list()`, both descriptions contain `run inputs`, `earlier steps' outputs` and `does not call a model`; only template_render's contains `file`; the two differ.
  - `test_template_steps_read_the_same_run_context[prompt|template_render]`: `db = WorkflowsDatabase(str(tmp_path / "wf.db"))`; `db.create_run(run_id=..., tenant_id="default", user_id="1", inputs={"topic": "autumn"}, workflow_id=None, definition_version=1, definition_snapshot={...})` as in `test_engine_retry_classifier.py:39-55`; `await WorkflowEngine(db).start_run(run_id, RunMode.SYNC)`; steps `s1` = prompt `first-{{ inputs.topic }}`, `s2` = the parametrized type with template `<{{ inputs.topic }}|{{ prev.text }}|{{ s1.text }}>`; `json.loads(db.get_latest_step_run(run_id=run_id, step_id="s2")["outputs_json"])["text"] == "<autumn|first-autumn|first-autumn>"`.
  - In `TestTemplateRenderAdapter`: `test_template_render_file_reads_the_run_context`: `resolve_workflow_file_path` monkeypatched (as `test_template_render_sanitizes_template_file_errors` does) to a `tmp_path` file containing `{{ inputs.topic }}/{{ prev.text }}/{{ value }}`; context `{"inputs": {"topic": "autumn", "value": "v"}, "prev": {"text": "p"}}`; the output text is `autumn/p/v`.
- [ ] **Step 2: Run them.** Expected: the description test FAILS (today's text says neither); the engine test FAILS for `template_render` (output is the raw template) and PASSES for `prompt`; the file test FAILS (`{{ inputs.topic }}` raises in the adapter's render, so the raw template comes back).
- [ ] **Step 3: Implement.** In `transform.py`, render with the run context, bare input names first so `{{ value }}` from inputs keeps working (`test_template_render_uses_context_inputs`): `render_context = {**(context.get("inputs") or {}), **context, **variables}`, then `render_context["prev"] = context.get("prev") or context.get("last") or {}`. For inline templates this adds nothing: the prompt adapter already renders with `{**context}`, and the engine pre-renders every config with the same context. A `template_file` template was never pre-rendered, so it now sees the whole run context (including `secrets`, `tenant_id` and `user_id`) for the first time; its author is the workflow's author, who can already reach the same context from an inline template, so the trust boundary does not move. A context key wins over an input of the same name (`user_id`, `tenant_id`, `last`, `secrets`, `run_id`, `inputs`, a step id), as the engine pre-render already does for inline templates; no existing test uses those names. Both go in the CHANGELOG line. Replace both strings in `registry.py` and the client's `BASE_STEP_REGISTRY.prompt.description`.
- [ ] **Step 4: Palette test** `it("shows the server's descriptions for Prompt Template and Template Render")`: `buildStepRegistry` with server steps `prompt` and `template_render` carrying the copy above; render the palette; type `template` into "Search nodes..." (this opens the matching categories); for each item, `fireEvent.focus` it and `expect(await screen.findByText(copy)).toBeInTheDocument()`. Expected: FAILS before the `trigger` change (the tooltip opens on hover only), PASSES after. Then add `trigger={["hover", "focus"]}`.
- [ ] **Step 5: Run** the server tests, the whole `TestTemplateRenderAdapter` class and the palette test. Expected: PASS. **Commit** `fix(workflows): Template Render reads the run context; both template steps say what they read (TASK-16535.22)`.

### Task 4: Name steps, never ids, in every message (TASK-16535.23)

**Files:**
- Modify: `apps/packages/ui/src/services/workflow-editor-definition.ts` (`nameStepsInMessage` at :119; the compile error at :56; the reopened label at :98)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/WorkflowCanvas.tsx` (`labelEdges` at :39)
- Test: `apps/packages/ui/src/services/__tests__/workflow-editor-definition.test.ts`, `apps/packages/ui/src/components/WorkflowEditor/__tests__/WorkflowCanvas.labels.test.ts`

**Interfaces:**
- Consumes: `getStepMetadata(type)` from `@/services/workflow-editor/step-registry` (Task 1); its default registry is `BASE_STEP_REGISTRY` with a humanized fallback, so it always returns a label.
- Produces: `stepLabel(node: WorkflowNode, registry: StepRegistry = BASE_STEP_REGISTRY): string` moves from `store/workflow-editor.ts:330` to `services/workflow-editor/step-registry.ts`, written `(node.data.label ?? "").trim() || getStepMetadata(node.data.stepType, registry)?.label || node.data.stepType` (an imported canvas may lack a label). Its importers (`useWorkflowEditorApi.ts`, `WorkflowCanvas.tsx`, `components/WorkflowEditor/WorkflowEditor.tsx` (line 52, used at 497 and 655), and the store itself; no test imports it) import it from there; one helper serves the compile error, `labelEdges` and the hook.

- [ ] **Step 1: Write the failing tests.**
  - `it("renames a quoted id only where the message names a step")`: node `{ id: "message", label: "Log" }`; text `Invalid config for step 'message': missing required field 'message'` → `Invalid config for step "Log": missing required field 'message'`, `stepIds: ["message"]`.
  - `it("leaves a quoted id that does not follow 'step'")`: text `unknown field 'message'` → unchanged, `stepIds: []`.
  - `it("names both steps in a routing message")`: nodes `a` (First), `b` (Second); `Step 'a' on_success points to unknown step 'b'` → `Step "First" on_success points to unknown step "Second"`, `stepIds: ["a", "b"]`.
  - `it("names an unlabelled step by its type in a compile error")`: a canvas whose one step has label `""` and stepType `branch` throws `Unsupported routing or configuration in Branch.`
  - `it("labels a reopened unnamed step by its type")`: `reopenWorkflowDefinition` of a definition without editor metadata, step `{ id: "s1", type: "wait_for_human", config: {} }` with no `name` → that node's label is `Human Approval`.
  - In `WorkflowCanvas.labels.test.ts`: an edge from a `wait_for_human` node with `sourceHandle: "approved"` to End is named `Connection from Human Approval (Approved) to End`; an edge from a single-output step keeps `Connection from <A> to <B>`.
  - The existing tests, including the 12-case round-trip and the two `nameStepsInMessage` tests, must still pass unchanged.
- [ ] **Step 2: Run them.** Expected: FAIL: "renames a quoted id only where the message names a step", "leaves a quoted id that does not follow 'step'" (today it becomes `"Log"` and rings the step), the compile-error and reopened-label tests, and the Approved edge test. PASS on base, as pins: "names both steps in a routing message" and the single-output edge test.
- [ ] **Step 3: Implement.**
  - `nameStepsInMessage`: match a quoted id only when it directly follows `step ` or `Step `; replace the quoted part, keep the word; keep longest-first and the first-occurrence order of `stepIds`.
  - Compile error: `stepLabel(node)`; reopened label: `step.name || getStepMetadata(step.type).label`.
  - `labelEdges`: when the source step's metadata has more than one output (`(meta?.outputs?.length ?? 0) > 1`: a test registry entry may have no `outputs`) and `e.sourceHandle` matches one, insert ` (<output label>)` after the source name.
- [ ] **Step 4: Run** the two test files and the Task 1 suite command. Expected: PASS. **Commit** `fix(workflow-editor): name steps, never ids, in messages and connection names (TASK-16535.23)`.

### Task 5: Seed required defaults on import (TASK-16535.24)

**Files:**
- Modify: `apps/packages/ui/src/store/workflow-editor.ts` (extract the node-seeding map from `loadStepTypes`, about line 424, into `seedRequiredDefaults(nodes, schemas)`; add an `importWorkflow(workflow)` action)
- Modify: `apps/packages/ui/src/components/WorkflowEditor/WorkflowEditor.tsx` (`handleImport`, about line 230: call `importWorkflow` instead of `loadWorkflow` plus `setState({ isDirty: true })`)
- Test: `apps/packages/ui/src/store/__tests__/workflow-editor.validate.test.ts` (or a new `workflow-editor.import.test.ts` beside it)

**Interfaces:**
- Produces: `importWorkflow: (workflow: ServerWorkflowDefinition) => void` on the store: in one `set`, the `loadWorkflow` state, `isDirty: true`, and every node's config through `withRequiredDefaults` with the current `stepSchemas`, so subscribers never see a half-imported canvas. `handleImport` keeps passing `{ ...workflow, id: undefined, version: undefined }`; it is the only import path (the only other `loadWorkflow` caller is the hook's `open`).

- [ ] **Step 1: Write the failing tests.** With `stepSchemas.delay = { required: ["milliseconds"], properties: { milliseconds: { type: "integer", default: 1000 } } }` and `stepTypesStatus: "ready"`:
  - `it("fills a required default when a canvas is imported")`: `importWorkflow` of a canvas whose Delay node has config `{}` → that node's config is `{ milliseconds: 1000 }`, `isDirty` is true, `validate()` reports no issue for it, and `compileWorkflowCanvas(saveWorkflow()).steps[0].config.milliseconds` is 1000.
  - `it("leaves a reopened workflow's config untouched")`: `loadWorkflow` of the same canvas → config stays `{}` and `isDirty` false (the #5866 rule).
  - `it("fills the default once when step types arrive after an import")`: with `getWorkflowStepTypes` deferred (it is already mocked in `workflow-editor.validate.test.ts`), `importWorkflow` while loading leaves config `{}`; resolving fills `{ milliseconds: 1000 }`; a forced reload leaves the same config object.
- [ ] **Step 2: Run them.** Expected: the import and arrive-after tests FAIL (`importWorkflow` does not exist); the reopen test passes on base.
- [ ] **Step 3: Implement** `seedRequiredDefaults` and `importWorkflow`; switch `handleImport` to it; `loadStepTypes` uses the same helper.
- [ ] **Step 4: Run** the store tests, `WorkflowEditor.unsaved.test.tsx` and the Task 1 suite command. Expected: PASS. **Commit** `fix(workflow-editor): fill required defaults when a canvas is imported (TASK-16535.24)`.

### Task 6: Verify, review, land

- [ ] **Step 1: Gates.** The Task 1 suite command, `lint:ui`, the UI type check (baseline count), `check-shared-hooks.mjs` and `check-ui-import-cycles.mjs`, `TLDW_TEST_NO_DOCKER=1 python -m pytest tldw_Server_API/tests/Workflows -q -n 4 --basetemp "$TMPDIR/wf-followups"` under the disk guard, `Helper_Scripts/ci/run_local_ci.py --fast --base origin/dev`, `test_quality_triage.py --enforce`, and `git merge-tree` against `origin/dev`. Add one CHANGELOG line under `[Unreleased]` `### Fixed`.
- [ ] **Step 2: Whole-branch review** by a clean subagent (opus) on `1631cc09a7..HEAD`, with this plan and its Review Focus.
- [ ] **Step 3: Land.** The owner decides: fold into #5861 as a fast-forward (it keeps #5861's queue place), or a separate PR to `dev` after #5861 merges.
- [ ] **Step 4: Close-out on the #5920 branch.** Mark .22 to .26 Done; amend .22's AC #1 to "each states what the template can read, the same for both (run inputs, the previous step and earlier steps' outputs), and template_render's names its one difference, loading the template from a file" and AC #2 to "the palette shows the server descriptions, and tests pin each description and the reading it promises"; amend .25's description to name the suppressions entry. File TASK-16535.31: "Workflows: Template Render's config does not match what it does": `strict` and `autoescape` are advertised and never applied; `template_file` is read but not in `TemplateRenderConfig`, whose `template` is required; GET step-types serves no schema for it, so the editor shows no Template field; a failed render returns the template unrendered and the step succeeds. Note in .23's close-out that reopened unnamed steps of one type now share a label (only the step rings tell them apart). Run `check_backlog_task_ids.py`.
