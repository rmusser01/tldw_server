# Workflows backend batch: reason codes, approver default, run and step fields

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** three server-side fixes from the 2026-12-17 Workflow Editor audit:
- TASK-16535.5: no prose in reason codes.
- The server half of TASK-16535.19: Human Approval defaults its approver.
- TASK-16535.20: step outputs, plus run and workflow timestamps, in the API.

**Architecture:**
- Each fix is additive or local:
  - one function in `core/Workflows/failures.py`;
  - one resolver in `core/Workflows/engine.py`, plus the schema maps and the create-time check in `api/v1/endpoints/workflows.py`;
  - optional response fields in `api/v1/schemas/workflows.py`, filled by the endpoints and by the step serializer in `core/Workflows/investigation.py`.
- There are no DB or migration changes: every value is already stored.

**Tech stack:** FastAPI, Pydantic v2, SQLite and PostgreSQL (`WorkflowsDatabase`), pytest.

**Spec:** the three task files are the spec, with the audit as context:
- `backlog/tasks/task-16535.5 - *.md`
- `backlog/tasks/task-16535.19 - *.md`
- `backlog/tasks/task-16535.20 - *.md`
- the audit: `Docs/Plans/2026-12-17-workflow-editor-nng-ux-audit.md`

These reach `dev` with #5856. Until then, read them at `origin/docs/workflow-editor-nng-ux-audit`.

**Base and landing.** The work is built on `fix/workflows-step-outputs-reason-codes-approver`, cut from #5842's head (`f47f13436c`). It lands in #5842 itself, as a fast-forward of #5842's branch.
- **Why not a dev base:**
  - #5842 makes the engine's `_reason_code_from_error` delegate to `failures.normalize_reason_code`, so a dev base would conflict.
  - A separate PR stacked on #5842 would also break: the queue rebases #5842 at the front, so `dev` gets rewritten copies of its commits and the stacked branch conflicts (`merge_queue.py:293` and `:1347`).
- **What folding buys:**
  - #5842 is already armed, at position 592 of 688. Folding keeps that place, with no force-push.
  - It honours TASK-16535.5's "land after #5842".
  - It answers the owner's "batch and queue them up".

## Global constraints

- **Ownership checks.** No new endpoint, and no change to auth or ownership. Every new field is read through the existing checks: `_get_authorized_run_or_404`, `get_run`'s tenant and owner checks, and `list_definitions`' tenant and owner filter.
- **Backwards compatible.**
  - Every new response field is optional, with a default of `None` (or `False` for the flag).
  - Existing fields keep their names, types and values.
  - A stored definition that sets `assigned_to_user_id` keeps that approver.
- **No new dependencies.** No DB schema changes and no migrations.
- **Python version.** The interpreter is `/Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python`; the worktree has no `.venv`. Run everything from the worktree root.
- **pytest.** Run every pytest call through the disk guard:
  `zsh ~/.cache/claude-tools/disk_guard.zsh /private/tmp/claude-501/s/537320877998/scratchpad/bt-<name> -- /Users/macbook-dev/Documents/GitHub/tldw_server/.venv/bin/python -m pytest <paths> -q -p no:cacheprovider --basetemp=/private/tmp/claude-501/s/537320877998/scratchpad/bt-<name>`
- **PostgreSQL.**
  - Docker is up. The `workflows_dual_backend_db` fixture (`tests/Workflows/conftest.py:48`) and `pg_restricted_backend` start Postgres on their own.
  - Never set `TLDW_TEST_NO_DOCKER`.
  - A Postgres-parametrized test that reports *skipped* has not run. Say so in the report.
- **Non-admin test users.**
  - Any test about who may read or approve must use a non-admin user, on both the `get_request_user` and the `get_auth_principal` overrides: `roles=["user"]`, `is_admin=False`, `permissions=[WORKFLOWS_RUNS_READ, WORKFLOWS_RUNS_CONTROL]`, and a matching `X-TLDW-Expected-User-ID` header where `require_expected_user` applies.
  - `_is_workflows_admin_user` checks roles and permissions and ignores `is_admin`. The `client_with_wf` fixture copied in 13 test files uses `roles=["admin"]`, which bypasses every ownership check.
- **Test quality.**
  - Before committing, run `Helper_Scripts/ci/test_quality_triage.py --enforce`, which reports new mock_density, stub_injection and tautology offenses. Fix the test; never raise the baseline.
  - Use real DB rows and real HTTP calls through `TestClient`, not mocks.
- **Git.** Never `git stash`. Never `--no-verify`.
- **Commits.** End every commit message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Logging.** Use Loguru. Never log step outputs or secrets.
- **Don't touch the fingerprint gate.** The OpenAPI fingerprint drift gate (`backend-required.yml:1116`) is skipped on dev PRs and already fails on this base. Don't regenerate it here.

## Review focus

These are inputs no task's happy-path tests reach. Each line is pinned by a test in its owning task.

1. **Codes already stored.**
   - Attempts and events written before this change, and every code in `_NON_RETRIABLE_REASONS`, `_POLICY_REASONS` and `_DEFINITION_REASONS`, must normalize to themselves.
   - `is_retriable_reason` re-normalizes its input, so a non-idempotent rule would change retry decisions. (Task 1)
2. **Timeouts get the `timeout` code, which is a deliberate change.**
   - Today, `TimeoutError("Timed out waiting…")` gives `"timed"`. The engine's own step timeout (`asyncio.wait_for`, with empty text) gives `""`, which the envelope turns into `"runtime_error"`. Both are category `runtime`.
   - After this change both give `"timeout"`, category `timeout`, and stay retryable. (Task 1)
3. **Templated approver.**
   - The shipped samples set `assigned_to_user_id` to `"{{ inputs.reviewer_user_id }}"`: `Samples/Workflows/pipeline_l2_acp.workflow.json:59` and `pipeline_l3_acp.workflow.json:48,70`.
   - Started without that input, the template renders blank. Today `_resolve_assigned_to` returns the literal template (`… or raw`). That gets stored as the step run's `assigned_to`, so only an admin can approve.
   - It must fall back to the run's user, and the stored `assigned_to` must be that user. (Task 2)
4. **Bad stored outputs.** A step's `outputs_json` may be invalid JSON, a list or a bare string. The steps endpoint must not 500: invalid JSON gives `outputs: null`, and a list or string comes back as stored. (Task 3)
5. **Timestamps on PostgreSQL.** PostgreSQL returns `datetime` for `TIMESTAMPTZ` and SQLite returns strings. Both must serialize as ISO-8601 strings that `datetime.fromisoformat` parses. (Task 3)

---

### Task 1: Reason codes never carry prose (TASK-16535.5)

**Files:**
- Modify: `tldw_Server_API/app/core/Workflows/failures.py` (`normalize_reason_code`, lines 48–60, and its docstring)
- Test: `tldw_Server_API/tests/Workflows/test_failure_reason_codes.py` (new)

**Interfaces:**
- Produces: `normalize_reason_code(error: BaseException | str | None) -> str`. The signature is unchanged.
  - `engine._reason_code_from_error` (engine.py:99) delegates to it after its own `ModerationExecutionError → "moderation_unavailable"` check.
  - It is idempotent on codes: for any code `c` it returns, `normalize_reason_code(c) == c`.

**Rule** (replaces the fixed separator order):
1. `None` gives `""`. `LLMPolicyRefusal` gives `LLMPolicyRefusal.failure_code`. Both are unchanged.
2. Strip and lowercase the text.
3. **Code prefix.** Find the text up to the *earliest* of `:`, `;`, `|`, newline or tab (or the whole text if none occurs). If that head, stripped, matches `^[a-z0-9][a-z0-9_.\-]*$`, return it.
4. **Code word.** If the first space-delimited word contains `_` (`^[a-z0-9]+(?:_[a-z0-9]+)+$`), return it. For example, `"timeout_exceeded after 30s"` gives `"timeout_exceeded"`.
5. **Exception-type mapping.** If `error` is a `TimeoutError` instance (which includes `asyncio.TimeoutError`), return `"timeout"`, even when its text is empty.
6. **Empty.** If the text is empty, return `""`, as before.
7. **Prose.** Otherwise return `"runtime_error"`, the generic code `build_failure_envelope` already falls back to.

Retryability (task AC#3):
- `"runtime_error"` is not in `_NON_RETRIABLE_REASONS`, so a prose-only failure stays retryable. That matches today's default for unknown codes.
- Decided on purpose: prose gives no signal that the cause is permanent, and the step's own retry config bounds the attempts.
- Say this in the docstring.

- [ ] **Step 1: Write the failing tests** in `test_failure_reason_codes.py` (marker `unit`):

```python
@pytest.mark.parametrize("text, code", [
    ("download_failed: HTTP 500 from origin", "download_failed"),
    ("402: quota exceeded for model", "402"),
    ("rate_limited; retry after 30", "rate_limited"),
    ("runtime_error", "runtime_error"),
    ("assigned_to_required", "assigned_to_required"),
    ("deadline_exceeded", "deadline_exceeded"),          # ModerationExecutionError reasons
    ("capacity_exhausted", "capacity_exhausted"),
    ("timeout_exceeded after 30s", "timeout_exceeded"),
    ("The provider rejected the credential while listing its models.", "runtime_error"),
    ("Could not reach http://host:8080: connection refused", "runtime_error"),
    ("Error while rendering the template", "runtime_error"),
    ("", ""),
])
def test_normalize_reason_code_keeps_codes_and_never_returns_prose(text, code): ...
    # normalize_reason_code(text) == code and normalize_reason_code(RuntimeError(text)) == code

def test_timeouts_map_to_timeout():
    # normalize_reason_code(TimeoutError("Timed out waiting for the provider")) == "timeout"
    # normalize_reason_code(asyncio.TimeoutError()) == "timeout"
    # build_failure_envelope(asyncio.TimeoutError(), step_type="llm"): core "timeout", category "timeout", retryable True

def test_every_known_code_normalizes_to_itself():
    # for c in _NON_RETRIABLE_REASONS | _POLICY_REASONS | _DEFINITION_REASONS
    #          | {"timeout", "runtime_error", "moderation_unavailable"}:
    #     assert normalize_reason_code(c) == c

def test_llm_policy_refusal_keeps_its_code(): ...   # unchanged behaviour, pinned

def test_engine_reason_code_from_error_matches():
    # engine._reason_code_from_error(RuntimeError(<prose>)) == "runtime_error"
    # engine._reason_code_from_error("download_failed: x") == "download_failed"
    # engine._reason_code_from_error(ModerationExecutionError("deadline_exceeded")) == "moderation_unavailable"

def test_prose_failure_is_retryable_and_categorised_runtime():
    # env = build_failure_envelope(RuntimeError(<prose>), step_type="llm")
    # env.reason_code_core == "runtime_error"; env.retryable is True; env.category == "runtime"
```

Also add one integration test of the run investigation. Drive a real failure through `WorkflowEngine`, with a step whose adapter raises `RuntimeError("The provider rejected the credential while listing its models.")`. Copy how `tests/Workflows/test_engine_retry_classifier.py` makes a failing step. Then assert that `build_run_investigation(db, run_id=...)["primary_failure"]["reason_code_core"] == "runtime_error"`. The attempt stores its code at failure time (engine.py:385), so this goes through the new rule.

- [ ] **Step 2: Run the new tests** and confirm what fails today:
  - the prose cases, which give `'the'`, `'could not reach http'` and `'error'`;
  - the timeout cases, which give `'timed'` and `''`.
- [ ] **Step 3: Implement the rule** in `normalize_reason_code`. Compile the two regexes at module level. Leave `_extract_reason_detail` unchanged.
- [ ] **Step 4: Run the new file and the related existing tests.** The dry run found that no existing test pins a code made from prose, so all of these should pass unchanged:
  - `tests/Workflows/test_engine_retry_classifier.py`
  - `tests/Moderation/surfaces/test_workflow_moderation.py`
  - every file `git grep -l -E 'normalize_reason_code|reason_code_core|_reason_code_from_error|is_retriable_reason' -- tldw_Server_API/tests` lists
- [ ] **Step 5: Commit** `fix(workflows): reason codes never carry prose (TASK-16535.5)`.

### Task 2: Human Approval defaults its approver to the run's user (TASK-16535.19, server half)

**Files:**
- Modify: `tldw_Server_API/app/core/Workflows/engine.py`, `_resolve_assigned_to` (about line 1926)
- Modify: `tldw_Server_API/app/api/v1/endpoints/workflows.py`:
  - In `_validate_definition_payload` (about lines 950–956), delete the `assigned_to_user_id` 422 check. Create, version, preflight and ad-hoc runs all share it.
  - Delete `"required": ["assigned_to_user_id"]` for `wait_for_human` and `wait_for_approval` in the validation map (about lines 915–934) and in the step-types map (about lines 3845–3866).
- Modify: `tldw_Server_API/tests/Workflows/test_workflow_preflight_api.py:85–98` and `:100–117`. They use `wait_for_human` with config `{}` as their canonical invalid definition. Switch them to `{"type": "llm", "config": {}}`, which still fails with "requires prompt or messages", and keep their assertions on the error shape.
- Modify: `Docs/Design/Workflows.md:109–110`. Say that the approver defaults to the person who starts the run. Check with `git ls-files Docs/Published | grep Design/Workflows` whether it is mirrored; if it is, run `Helper_Scripts/refresh_docs_published.sh` and commit the mirror diff.
- Test: `tldw_Server_API/tests/Workflows/test_human_step_default_approver.py` (new)

**Interfaces:**
- `WorkflowEngine._resolve_assigned_to(step_type, step_cfg, context) -> str | None` is an instance method and keeps its signature.
  - A string value is rendered with `apply_template_to_string(raw, context)`. Drop the `or raw` fallback.
  - It is *unresolved* when it is missing, `None` or a bool, when it is blank, when it renders blank, or when the render raises.
  - When it is unresolved, return `str(context["user_id"])` if `context.get("user_id")` is set. The engine sets that from the run at engine.py:760 and :1416, as a str, on normal, ad-hoc and scheduled runs.
  - `assigned_to_required` is still raised when neither the config nor the context gives a user.
  - Call sites 802 and 1313 pass the raw config, so this one function covers every path.
- The step-types map gives `assigned_to_user_id` a `"description"` for both steps: `"Who can approve. Leave empty to assign the person who starts the run."`

- [ ] **Step 1: Write the failing tests.** Use markers `integration` and `unit`, SQLite only, and a **non-admin** user (Global constraints):
  - `test_definition_without_approver_is_accepted`: `POST /api/v1/workflows` with a `wait_for_approval` step whose config is `{}` returns 201. It returns 422 today.
  - `test_step_types_do_not_require_an_approver`: `GET /api/v1/workflows/step-types` lists `wait_for_human` and `wait_for_approval` with no `assigned_to_user_id` in `required`, and with the description above.
  - `test_run_without_approver_waits_for_its_starter_who_can_approve`:
    - Run a `wait_for_approval` workflow with no approver through the real engine, until `waiting_approval`. Copy how the existing approval tests drive a run (`git grep -l waiting_approval -- tldw_Server_API/tests`).
    - Assert that the stored step run's `assigned_to == run.user_id`.
    - Then, as that **non-admin** user, `POST /api/v1/workflows/runs/{run_id}/steps/{step_id}/approve` returns 200.
  - `test_blank_template_approver_is_stored_as_the_run_user`: the same run with `{"assigned_to_user_id": "{{ inputs.reviewer_user_id }}"}` and no such input. The stored `assigned_to` equals `run.user_id`, and the non-admin starter can approve. Today it stores the template string.
  - `test_explicit_approver_is_kept`: `WorkflowEngine(db)._resolve_assigned_to("wait_for_human", {"assigned_to_user_id": 42}, {"user_id": "7"}) == "42"`.
  - `test_rendered_template_approver_is_kept`: the same call with `"{{ inputs.reviewer_user_id }}"` and context `{"user_id": "7", "inputs": {"reviewer_user_id": 9}}` gives `"9"`.
- [ ] **Step 2: Run them** and confirm what fails today:
  - the first four fail;
  - in the blank-template case, the stored `assigned_to` is the literal template.
- [ ] **Step 3: Implement** the resolver change, the 422 removal, the `required` removals, the description, the two preflight test swaps and the docs line.
- [ ] **Step 4: Run the new file and the related existing tests:** `test_workflow_preflight_api.py`, plus `git grep -l -E 'wait_for_human|wait_for_approval|assigned_to|approve' -- tldw_Server_API/tests/Workflows`. All must pass.
- [ ] **Step 5: Commit** `feat(workflows): Human Approval defaults its approver to the run's user (TASK-16535.19)`.

### Task 3: Step outputs, plus run and workflow timestamps, in the API (TASK-16535.20)

**Files:**
- Modify: `tldw_Server_API/app/api/v1/schemas/workflows.py`:
  - `WorkflowDefinitionResponse` (line 149) gains `created_at` and `updated_at`, each `WorkflowTimestamp | None = None`.
  - `WorkflowRunResponse` (line 179) gains `created_at`, `started_at` and `ended_at`, each `WorkflowTimestamp | None = None`.
  - `WorkflowRunStepResponse` (line 266) gains `outputs: Any | None = None` and `outputs_truncated: bool = False`.
- Modify: `tldw_Server_API/app/core/Workflows/investigation.py`, `_serialize_step` (line 198). It adds both output fields.
- Modify: `tldw_Server_API/app/api/v1/endpoints/workflows.py`:
  - **Definitions.** `list_definitions` (`WorkflowDefinitionResponse(` at about line 1573) fills `created_at` and `updated_at` from the row. The create (about 1554) and version (about 1670) constructions don't hold the stored row, so they stay `None`.
  - **Runs.** Five `WorkflowRunResponse(` constructions hold a `WorkflowRun`: about lines 1304, 1883, 2007, 2366 and 2446 (`get_run`). Each fills the three run timestamps from it. The queued placeholder at about line 1993 stays `None`.
- Modify: `Docs/Design/Workflows.md:39`. List the new fields. Run the mirror check from Task 2 again.
- Test: extend `tldw_Server_API/tests/Workflows/test_workflow_response_timestamps.py`. Its `workflow_db` fixture runs SQLite and Postgres through `pg_restricted_backend`; reuse its `seed()` helper. Put the steps-listing tests in a new `tldw_Server_API/tests/Workflows/test_workflow_step_outputs_api.py`.

**Interfaces:**
- `MAX_STEP_OUTPUTS_CHARS = 65536` is a module constant in `investigation.py`.
- `_serialize_step(...)` adds two keys:
  - `outputs`: the parsed JSON when `len(outputs_json) <= MAX_STEP_OUTPUTS_CHARS`. It is `None` when the column is empty, the JSON is invalid, or the text is over the cap.
  - `outputs_truncated`: `True` only when the text is over the cap.
- Lists and strings are returned as stored; `outputs` is typed `Any`.
- Invalid JSON is logged at debug with the step id only, never the content.
- `build_run_investigation` uses `_serialize_step` too, so its `failed_step` gains the same fields. That is intended.
- The cap is per step only. A response budget across a whole run is a known ceiling: mark it with a `ponytail:` comment.

- [ ] **Step 1: Write the failing tests** (marker `integration`):
  - `test_workflow_list_returns_created_and_updated_times[sqlite|postgres]`:
    - Override `_get_db` with the fixture's DB and use a non-admin owner.
    - Each `GET /api/v1/workflows` item has `created_at` and `updated_at`, and both parse with `datetime.fromisoformat`.
  - `test_run_returns_start_and_end_times[sqlite|postgres]`: `GET /api/v1/workflows/runs/{id}` has `created_at`, `started_at` and `ended_at`. All three parse, and `ended_at >= started_at`. Seed with `create_run` and `update_run_status(..., started_at=, ended_at=)`.
  - `test_run_steps_return_each_steps_outputs[sqlite|postgres]`:
    - Seed with `create_step_run` and `complete_step_run(outputs={"text": "hello"})`.
    - `GET /runs/{id}/steps` returns `outputs == {"text": "hello"}` with `outputs_truncated` false.
  - `test_large_step_outputs_are_truncated_with_a_flag[sqlite|postgres]`: a step whose `outputs` serialize to more than 65536 characters returns `outputs` null and `outputs_truncated` true.
  - `test_stored_outputs_of_any_shape_do_not_break_the_listing` (SQLite):
    - `complete_step_run(outputs=[1, 2])` gives `[1, 2]`.
    - For `"text"`: `complete_step_run` writes `json.dumps(outputs or {})` (Workflows_DB.py:2843), so a bare string goes through it. Assert it comes back as `"text"`.
    - `"not json"` can't be written through `complete_step_run`. Use `db._conn.execute("UPDATE workflow_step_runs SET outputs_json=? WHERE step_run_id=?", ...)`, as `test_engine_retry_classifier.py:78` does, and assert it comes back as `null`.
    - All three return 200.
  - `test_another_users_run_steps_are_not_found` (SQLite):
    - The run belongs to user 1. The caller is a non-admin user `id=2`, per Global constraints.
    - `GET /runs/{id}/steps` returns 404, and so does `GET /runs/{id}`.
- [ ] **Step 2: Run them** and confirm they fail on the missing fields, except the 404 test, which already passes. The Postgres cases must run, not skip.
- [ ] **Step 3: Implement** the schema fields, the serializer, the endpoint fills and the docs line.
- [ ] **Step 4: Run both test files and the existing contract tests:**
  - `git grep -l -E 'WorkflowRunResponse|WorkflowRunStepResponse|WorkflowDefinitionResponse|/runs/.*/steps|list_definitions|build_run_investigation' -- tldw_Server_API/tests`
  - every file in `tldw_Server_API/tests/Workflows/` whose name contains `investigation`, `api` or `endpoint`

  All must pass.
- [ ] **Step 5: Commit** `feat(workflows): step outputs and run and workflow timestamps in the API (TASK-16535.20)`.

### Close-out (controller, after the final review)

- [ ] **Backlog** (backlog-py):
  - .5 and .20 become Done, with ACs and DoD ticked and evidence notes.
  - .19 stays To Do, with a note: AC#2 is done server-side. AC#1, #3, #4 and #5 are UI work that waits for #5861.
  - The three task files exist only on #5856's branch, not on this base, so record all of this in the quick-wins close-out branch (`chore/workflow-editor-quick-wins-closeout`). That branch opens after #5856 and #5861 merge.
- [ ] **Local gates:**
  - `run_local_ci.py --fast --base origin/dev`
  - the full `tldw_Server_API/tests/Workflows` directory on both backends, through the disk guard
  - `tests/Moderation/surfaces/test_workflow_moderation.py`
  - `test_quality_triage.py --enforce`
  - `Helper_Scripts/ci/check_backlog_task_ids.py`
- [ ] **Land in #5842.**
  - Confirm that #5842's remote head is still `f47f13436c` and the PR is still armed.
  - Push this branch to `fix/workflows-retry-400-and-offloop-terminate` as a fast-forward.
  - Confirm the arm time is unchanged.
  - Update #5842's title and body. The body gets the waiver Change summary section, these three fixes and the local evidence, since dev CI runs sanity checks only.
