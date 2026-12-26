# `/workflow-editor`: NN/g Heuristic UX Audit

**Date:** 2026-12-17
**Branch:** `dev` @ `99539ddd47` (code references below re-checked at `f34f2c70eb`)
**Surface:** `/workflow-editor`, which the header nav labels "Workflows" (`apps/packages/ui/src/components/WorkflowEditor/*`, `hooks/useWorkflowEditorApi.ts`, `store/workflow-editor.ts`, `services/workflow-editor-definition.ts`). `/chat-workflows` is a separate module and is not covered.
**Method:** Live walkthrough against a full stack, with no mocking. A fresh browser profile was driven with real clicks and drags (Playwright over CDP with the installed Chrome). Each finding was then checked against the source, and an independent review re-checked the code claims.
**Stack under test:** tldw API `:8031` (single-user mode, no LLM provider configured) and the Next.js WebUI dev server `:8091`, both from this commit.
**Tasks walked:**
1. Open the page cold.
2. Build Start → Log → Human Approval → End.
3. Save and run it.
4. Approve the run.
5. Build and run a workflow whose LLM step fails.
6. Reopen saved work.
7. Try a Branch.
8. Leave with unsaved changes (open the page again by URL).
9. Use a 390 px viewport.
10. Use the keyboard only.

**Backlog:** parent TASK-16535, one subtask per fix (TASK-16535.1 to .21). TASK-16535.20 is the server prerequisite for the run-output and timestamp fixes.
**ADR required:** no. The fixes change the editor and add fields to existing Workflows API responses; no new module, store or endpoint.

---

## Scorecard: 14/40

Each heuristic is scored 0 to 4, as in the `/chat` audits (16/40 on 2026-09-19).

| # | Heuristic | Score | Headline |
|---|-----------|-------|----------|
| 1 | Visibility of system status | 2 | Save state is clear ("Saved version 1"), but run results are never shown and statuses are raw codes |
| 2 | Match system / real world | 1 | "LLM Prompt" does not call an LLM; internal step ids, raw JSON and user-id fields |
| 3 | User control and freedom | 1 | Unsaved work is lost on reload; no delete, retry or run history |
| 4 | Consistency and standards | 2 | Two different Run buttons; duplicated fields; light controls on a dark canvas |
| 5 | Error prevention | 1 | Offers six steps that can never be saved; "Validation clear" while a required field is empty |
| 6 | Recognition rather than recall | 2 | Branch asks for step ids by hand; approval asks for a numeric user id |
| 7 | Flexibility and efficiency | 2 | Good shortcuts and palette search, but new nodes land on other nodes and nothing connects itself |
| 8 | Aesthetic and minimalist | 1 | The LLM step's form has about 30 ungrouped fields |
| 9 | Error recovery | 1 | Errors name `node-1797…` ids; a failure is tagged "the" |
| 10 | Help and documentation | 1 | No onboarding, empty-state guidance or link to documentation |

---

## Severity 4: blocks the job or loses work

### Unsaved work is lost on reload, with no warning (TASK-16535.1)
- **What happened:** I built a workflow with a Branch step, went to Settings, then opened `/workflow-editor` again by URL. It reopened as a blank "Untitled Workflow" with only Start and End.
- **Cause:** the draft lives only in memory, in the module-level store.
  - An in-app route change keeps it, because the hook skips its reset while the canvas has nodes or unsaved changes (`hooks/useWorkflowEditorApi.ts:56` and `:91`).
  - A reload, a tab close or opening the page by URL loses it: nothing persists the draft, and there is no `beforeunload` handler.
- **Related:** Import also replaces a canvas with unsaved changes without asking. New Workflow and Open saved ask, through the browser's native `confirm()`.

### Six steps are offered that can never be saved (TASK-16535.2)
- **Branch:**
  - Its three outputs (true, false, default) are unlabeled dots on the node.
  - Dragging any of them to End is refused without a message.
  - Saving then reports the unrelated "Connect every step from Start through End."
  - Even when connected, the canvas compiler rejects every Branch step (`services/workflow-editor-definition.ts:54`).
  - Its config asks for "True Next" and "False Next" as free-text step ids, which the UI never shows.
- **Five control steps:** `acp_stage`, `retry`, `cache_result`, `checkpoint` and `workflow_call` get the fallback "control" ports from `step-registry.ts`. A control output connects only to a control input (`connection-validation.ts:16`), and no step has one, so they cannot reach End either.

### The approval card does not show what is being approved (TASK-16535.3)
- **Wrong data:** the card showed "Review the server-provided step output before responding." and the approval step's own status, `{ "__status__": "waiting_human", "assigned_to": "1" }`. The previous step's output, the thing the reviewer should judge, is not shown.
- **Instructions dropped:** the instructions I set ("Check the greeting looks right") were saved in the definition but never shown.
  - The card's prompt comes from `outputs.reason` (`hooks/useWorkflowEditorApi.ts:186`).
  - `wait_for_human` returns only `__status__` and `assigned_to` (`core/Workflows/engine.py:2101`), although the pause path already reads `wait_payload["reason"]` (`engine.py:1194`).
- **Server prerequisite:** the API returns no step outputs yet (TASK-16535.20).

### Steps cannot be connected from the keyboard (TASK-16535.21)
- **What fails:** connection handles are not focusable (no `tabindex`). A keyboard-only user can add steps (Enter in the step library) but cannot connect them, so they cannot build any workflow.
- **Standard:** this fails WCAG 2.1.1 (Keyboard), Level A.
- **Effort:** this is the largest of the four fixes. It is listed under "Larger" in the recommended order.

---

## Severity 3: major

### Run results are invisible (TASK-16535.4, needs TASK-16535.20)
- **Lost output:** the Log step rendered "Hello Ada", and that text appears nowhere in the UI.
- **Misleading result:** the "Server output" after approval was `{"decision": "approved"}`, the last step's output.
- **No step view:** the timeline lists steps with their durations, but no step's output can be read.
- **Server gap:** no endpoint returns step outputs. `WorkflowRunStepResponse` has none, and neither does the investigation's step serializer.

### Failure reasons are cut from the error message (TASK-16535.5, server)
- **What happened:** an LLM step failed with "The provider rejected the credential while listing its models." The diagnostics showed the reason chip **"the"**, then "runtime", "step" and "Retryable". The attempt line read "the • The provider rejected the credential … • unsafe".
- **Cause:** the reason code is cut from the error text at its first separator, tried in a fixed order: `:` first, then `;`, `|`, newline, tab and space.
  - A message with no colon is cut at its first space.
  - A message with a later colon keeps all the prose before that colon.
- **Two copies:** `normalize_reason_code` in `core/Workflows/failures.py`, and `_reason_code_from_error` at `core/Workflows/engine.py:94`. The engine's copy drives retry consumption and the events' `reason_code`.
- **Knock-on:** `is_retriable_reason("the")` is true, so the failure is labelled retryable. The server's own retry recommendation for the same failure was "unsafe".
- **Ordering:** #5842 edits both files to recognise policy refusals, so this fix follows it.

### Errors are not tied to what is wrong (TASK-16535.7)
- **Status said clear:** while the Log step's required Message was empty, the status strip read "Validation clear".
- **Internal id:** Save then failed with "Invalid config for step 'node-1797551068800-4bnau34': missing required field 'message'". The canvas's own compile errors already use the step label; this one comes from the server, which names the step id.
- **Wrong place:** the error is a banner above the canvas, and neither the node nor the field is marked.
- **Stale:** the banner stays after the field is filled.

### The LLM step's form is overwhelming (TASK-16535.8)
The "LLM" step shows about 30 fields in one list. Several are aliases of one setting:
- Provider / Api Provider
- Model / Model Id
- Prompt / Input / Template
- Messages / Messages Payload
- System Message / System / System Prompt
- Max Tokens / Max Completion Tokens

Raw API parameters sit beside them: Logit Bias, N, User, Seed, Tool Choice and Response Format.

The fields come from the server's step schema (`_llm_step_schema_base`). Its `additionalProperties: true` would keep the aliases valid in saved definitions even if the schema stopped listing them.

### Misleading and duplicate step names (TASK-16535.9)
- **"LLM Prompt":** listed first under "AI & LLM", it is the `prompt` step type, which the server describes as "Render a templated prompt without calling an LLM". The step that calls a model is "LLM" (`store/workflow-editor.ts:319`, `step-registry.ts:103`).
- **Duplicates:** "Human Approval" (`wait_for_human`) and "Wait For Approval" (`wait_for_approval`) appear side by side, and searching "LLM" returns 23 steps.
- **Size:** the library holds 130 step types.

### No way to manage saved work or past runs (TASK-16535.10, TASK-16535.11)
- **Open saved:** this is a dropdown that lists every version as its own item, for example "Haiku (no LLM configured) — version 2" and "… — version 1".
- **Missing:** no updated date, no last-run status, no delete.
- **Data model:** each version is its own row, and versions share only their name. `DELETE /api/v1/workflows/{id}` removes one version, and the list returns no timestamps (TASK-16535.20).
- **No run history:** the server kept both runs (`GET /api/v1/workflows/runs` returned one succeeded and one failed), but after "Reset" the editor has no way back to them.

### Canvas focus, names and contrast (TASK-16535.13)
- **No focus indicator:** canvas nodes and edges take focus, but show no visible focus ring.
- **Internal ids read aloud:** edges are announced as "Edge from node-1797551698528-0oqc1oc to node-1797551722800-fbo5wzy".
- **Zoom controls:** near-white icons (`rgba(231, 233, 238, 0.85)`) on a near-white background (`rgb(254, 254, 254)`), about 1.1:1 contrast against the 3:1 that WCAG 1.4.11 asks for.
- **Page structure:** the page has no `<h1>`, and `document.title` is empty. The title is missing on most web pages: `getRouteDocumentTitle` is wired only into the extension shell.
- **Unlabeled outputs:** Human Approval's two outputs (approved, rejected) are unlabeled.

---

## Severity 2: minor

- **Narrow viewport (TASK-16535.14):**
  - At 390 px the page is 546 px wide, so the toolbar pushes Save and More actions off-screen.
  - The minimap covers about a third of the canvas.
  - At 1440 px the minimap also covered a newly added node's output handle, so a connection drag could not reach it.
- **Plain language and clutter (TASK-16535.15):**
  - The status strip shows "Step types ready", "Run idle", "Run waiting_human" and "Run completed", and the status bar shows the raw status again.
  - There are two Run buttons: the strip's opens the panel, and the panel's starts a run.
  - Import and Export appear in both the strip and the More menu.
  - A blank new workflow shows "2 warnings".
  - The run id is shown twice ("Server run:" and "Run ID:").
  - Each node's type badge ("START", "LOG", "HUMAN APPROVAL") repeats its label while the label is the default.
- **Elapsed time goes backwards (TASK-16535.16):** it showed 0:03 while waiting for approval, then 0:01 once the run finished. A finished run's time comes from step start and end times, because the run response has no start or end time of its own.
- **Run inputs are a raw JSON box (TASK-16535.17):** typing `{topic: autumn}` showed "Workflow request failed: Expected property name or '}' in JSON at position 1 (line 1 column 2)".
- **New nodes land on top of others (TASK-16535.18):**
  - Adding Log from the palette placed it over the End node.
  - Nothing is connected automatically, even when one node is selected.
- **No retry (TASK-16535.6):**
  - A failed run labelled "Retryable" offers only "Reset", although the server has `POST /api/v1/workflows/runs/{id}/retry`.
  - The recommended action ("Inspect workflow definition, inputs, or policy state before retrying.") does not name the fix, which here was "add a provider API key".
  - The label itself came from the misparsed reason code above, so this follows TASK-16535.5.
- **No first-run guidance (TASK-16535.12):**
  - A new workflow is a blank Start–End canvas with no hint on adding or connecting steps, and no link to documentation.
  - `GET /api/v1/workflows/templates` returns four templates, but none could open on the canvas today. All four have tags, which the canvas refuses (`services/workflow-editor-definition.ts:73`). The three `pipeline_l*_acp` templates also use `acp_stage` steps and `on_failure` routing.
- **Smaller items (TASK-16535.19):**
  - Nothing shows or announces that the workflow name can be edited: it is a plain button whose text is the name. A rename commits on blur or Enter.
  - Human Approval requires "Assigned To User Id", a number most users do not know.
  - When the server is not configured, the page shows plain red text pointing to Settings with no link. Save and Run are disabled with no reason given.

---

## What is good: keep it

- Icon-only buttons have accessible names (Undo, Redo, Toggle Grid, Toggle Minimap, More actions, Duplicate node, Delete node).
- Shortcuts: Cmd/Ctrl+S saves, and Cmd/Ctrl+Z / Shift+Z undo and redo. Shortcuts are skipped while typing in a field.
- The palette can be searched (including by alias), and Enter on a palette item adds it.
- The save-state pills tell the truth: "Unsaved changes", "Saved version N" and "Not saved on server".
- A failed node is outlined on the canvas with its error inline.
- Approve and Reject are clear, and the run is bound to the saved version it started from.
- Run submission is idempotent: a lost acknowledgement is reported as "unknown outcome" instead of starting a second run.

## Recommended order

1. **Quick wins:**
   - .1 leave prompt
   - .2 hide the steps the canvas cannot save
   - .7 errors by step label, marked on the node and field
   - .9 rename "LLM Prompt"
   - .13 focus, names, contrast, title and `<h1>`
   - .15 plain-language statuses
2. **Next:**
   - .20 server: step outputs and timestamps
   - .3 approval card, after .20
   - .4 run results, after .20
   - .5 server reason codes, after #5842
   - .6 retry, after .5
   - .10 saved-workflows list
   - .11 run history
   - .16 timer
   - .17 inputs form
   - .18 node placement
3. **Larger:**
   - .21 keyboard connections (severity 4)
   - .8 LLM form grouping
   - .12 first-run guidance
   - .14 narrow viewport

## Reproduction environment

```bash
# backend + WebUI from a worktree of this commit (machine load average 70-110 during the run;
# the first compile of /workflow-editor took 4.1 min in dev mode, which is not a finding)
TLDW_API_START_DELAY=1500 TLDW_PYTHON=<repo>/.venv/bin/python TLDW_VENV_DIR=<repo>/.venv \
TLDW_SKIP_INSTALL=1 TLDW_API_PORT=8031 TLDW_WEBUI_PORT=8091 TLDW_WEBUI_DEV=1 ./quick-launch.sh all
# Settings > tldw Server: Single User (API Key), key from tldw_Server_API/Config_Files/.env, Save, Test Connection
# headless Chrome with --remote-debugging-port, driven by Playwright connectOverCDP (one script per step)
```

**Not available in this environment:**
- **An LLM provider:** the failure case is therefore a provider credential error.
- **`@axe-core/playwright`:** no automated axe scan was run during the audit, and the accessibility findings above were measured directly. *Correction (2026-12-18):* the package is installed, in `apps/tldw-frontend/node_modules` (4.11.1), not `apps/node_modules`, which is where the audit looked. The scan was simply not run. `stage4-axe-high-risk-routes.spec.ts -g "Workflow Editor"` passes after #5874.

**Not judged:**
- **Live-only figures:** the 130 step types, 23 "LLM" hits and 546 px width depend on the server's step list and the theme at this commit.
- **A failed run showing 0:00:** this is correct for a sub-second failure.
