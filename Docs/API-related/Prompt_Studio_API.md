# Prompt Studio API

The Prompt Studio module provides a structured workflow to design, version, test, evaluate, and optimize prompts within projects. It exposes cohesive APIs for projects, prompts (with versioning), test cases, evaluations, optimizations, and real-time updates.

## Overview

- Projects group all Prompt Studio entities (prompts, test cases, evaluations, optimizations) under a workspace.
- Prompts are versioned. Every update creates a new immutable version for reproducibility.
- Test cases define inputs, expected outputs, tags, and a golden flag; they form the corpus for evaluation.
- Evaluations run a prompt (or prompt version) against a set of test cases and save metrics.
- Optimizations run strategies to iteratively improve prompts (e.g., iterative refinement, hyperparameter tuning).
- Real-time updates are available via WebSocket with SSE fallback.

Authentication follows the server's standard modes (single-user API key or multi-user JWT). Endpoints are project-scoped: reads require access, writes require write access. Rate limits apply to generation/optimization endpoints.

### Auth + Rate Limits
- Single-user: header `X-API-KEY: <key>`
- Multi-user: header `Authorization: Bearer <JWT>`
- Rate limits: applied to generation (`/generate`, `/execute`) and optimization endpoints; listing/CRUD use standard limits.

Tag in OpenAPI: `prompt-studio`.

Auth headers
- Single-user: `X-API-KEY: <key>`
- Multi-user: `Authorization: Bearer <JWT>`

### Test/CI Environment Variables (Prompt Studio)
- `TLDW_PS_BACKEND=sqlite|postgres` - for the heavy optimization suite, pick a single backend per run (default: sqlite).
- `TLDW_PS_STRESS=1` - enable larger datasets/iterations in heavy tests.
- `TLDW_PS_TC_COUNT` - override test-case volume (default 250; stress 1000).
- `TLDW_PS_ITERATIONS` - override iteration count (default 5; stress 10).
- `TLDW_PS_OPT_COUNT` - override concurrent optimizations (default 3; stress 8).
- `TLDW_TEST_POSTGRES_REQUIRED=1` - fail fast if Postgres probe fails (otherwise Postgres tests are skipped when unreachable).
- `TLDW_PS_SQLITE_WAL=1` - opt-in to WAL for per-test SQLite DBs (default: DELETE mode for CI tidiness).
- `TLDW_PS_JOB_LEASE_SECONDS` - lease window for processing jobs in the Prompt Studio queue (default: 60). Expired processing jobs are reclaimed.
- `TLDW_PS_HEARTBEAT_SECONDS` - heartbeat interval override for renewing job leases during processing (default: lease/2 up to 30s).

### Strategy Parameters (validation highlights)
- `beam_search`:
  - `beam_width` ≥ 2, `max_candidates` ≥ `beam_width` (if both provided)
  - `diversity_rate` in [0, 1], `prune_threshold` in [0, 1]
  - `length_penalty` in [0, 2]
  - `candidate_reranker`: one of `none|score|diversity|hybrid`
- `anneal` (simulated annealing):
  - `cooling_rate` in (0, 1], `initial_temp` > 0, `min_temp` ≥ 0 and ≤ `initial_temp`
  - Optional schedule: `exponential|linear|cosine`
  - If `schedule=linear` and `step_size`/`epochs` provided, enforce `step_size * epochs ≤ (initial_temp - min_temp)`
- `genetic`:
  - `population_size` ≥ 2, `mutation_rate` in [0, 1], `crossover_rate` in [0, 1], `elitism` ≥ 0
  - `selection`: `tournament|roulette|rank`
  - `crossover_operator`: `one_point|two_point|uniform`
- `hyperparameter`, `random_search`:
  - `max_trials` ≥ 1 (if provided)
  - `max_tokens_range`: `[min, max]` with `1 ≤ min < max ≤ 100000`

## More Examples

### Update Project
```bash
curl -X PUT "http://localhost:8000/api/v1/prompt-studio/projects/update/1" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '{"description": "Updated description"}'
```

### Delete Project (soft)
```bash
curl -X DELETE "http://localhost:8000/api/v1/prompt-studio/projects/delete/1" \
  -H "X-API-KEY: $API_KEY"
```

### Archive / Unarchive Project
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/projects/archive/1" -H "X-API-KEY: $API_KEY"
curl -X POST "http://localhost:8000/api/v1/prompt-studio/projects/unarchive/1" -H "X-API-KEY: $API_KEY"
```

### Update Test Case
```bash
curl -X PUT "http://localhost:8000/api/v1/prompt-studio/test-cases/update/101" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '{"name": "Short text (v2)", "is_golden": true}'
```

### Delete Test Case
```bash
curl -X DELETE "http://localhost:8000/api/v1/prompt-studio/test-cases/delete/101" \
  -H "X-API-KEY: $API_KEY"
```

### Delete Evaluation
```bash
curl -X DELETE "http://localhost:8000/api/v1/prompt-studio/evaluations/501" -H "X-API-KEY: $API_KEY"
```

### Cancel Optimization
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/optimizations/cancel/701" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '"Stopping for manual review"'
```

The request cancels the project owner's latest matching job before updating an active optimization. A rejected job cancellation returns HTTP 409. A Jobs storage failure returns HTTP 500. If the optimization has no job, its active record can still be cancelled. A completion already published by a newer attempt is preserved.

### Record an Optimization Iteration
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/optimizations/iterations/701" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '{"iteration_number": 4, "metrics": {"accuracy": 0.82}, "tokens_used": 1400, "cost": 0.08}'
```

### List Optimization Iterations
```bash
curl -X GET "http://localhost:8000/api/v1/prompt-studio/optimizations/iterations/701?page=1&per_page=20" \
  -H "X-API-KEY: $API_KEY"
```

### Get Optimization History & Timeline
```bash
curl -X GET "http://localhost:8000/api/v1/prompt-studio/optimizations/history/701" -H "X-API-KEY: $API_KEY"
```

The `job` field contains the newest matching job. The `timeline` contains up to 50 matching jobs, oldest first. Both use the project owner's jobs for this optimization. Jobs that share a creation time follow numeric Jobs ID order.

## Endpoints

### Projects
- Create: `POST /api/v1/prompt-studio/projects/`
- List: `GET /api/v1/prompt-studio/projects/`
  - Query params: `page`, `per_page`, `status`, `include_deleted`, `search`
  - Example response:
    ```json
    {
      "success": true,
      "data": [
        { "id": 1, "uuid": "f9e3...", "name": "Demo Project", "status": "active" }
      ],
      "metadata": { "page": 1, "per_page": 20, "total": 1, "total_pages": 1 }
    }
    ```
- Get: `GET /api/v1/prompt-studio/projects/get/{project_id}`
- Update: `PUT /api/v1/prompt-studio/projects/update/{project_id}`
- Delete: `DELETE /api/v1/prompt-studio/projects/delete/{project_id}?permanent=false`
- Archive: `POST /api/v1/prompt-studio/projects/archive/{project_id}`
- Unarchive: `POST /api/v1/prompt-studio/projects/unarchive/{project_id}`
- Stats: `GET /api/v1/prompt-studio/projects/stats/{project_id}`

### Prompts (Versioned)
- Create: `POST /api/v1/prompt-studio/prompts/create`
- List: `GET /api/v1/prompt-studio/prompts/list/{project_id}`
  - Query params: `page`, `per_page`, `include_deleted`
  - Example response:
    ```json
    {
      "success": true,
      "data": [
        { "id": 12, "project_id": 1, "name": "Summarizer", "version_number": 2 }
      ],
      "metadata": { "page": 1, "per_page": 20, "total": 1, "total_pages": 1 }
    }
    ```
- Get: `GET /api/v1/prompt-studio/prompts/get/{prompt_id}`
- Update (new version): `PUT /api/v1/prompt-studio/prompts/update/{prompt_id}`
- History: `GET /api/v1/prompt-studio/prompts/history/{prompt_id}`
- Revert (new version): `POST /api/v1/prompt-studio/prompts/revert/{prompt_id}/{version}`
- Execute (simple): `POST /api/v1/prompt-studio/prompts/execute`

The execute endpoint returns `output`, `tokens_used` and `execution_time` in seconds. An explicit empty output on a successful execution remains an empty string. A missing prompt returns HTTP 404. Provider failures, including malformed completions, return HTTP 502 without provider details.

Legacy user templates accept `{name}`, `{{name}}`, `$name` and `<name>`. Values are inserted literally in one pass. Legacy system instructions remain literal during execution.

The existing per-variable limit applies before assembly. Studio rejects requests over 500,000 characters across all message contents before contacting the provider. The total includes actual input substitutions, system instructions, rendered examples, modules and signature instructions. The execute endpoint returns HTTP 400 with `error_code` set to `prompt_length_limit`. Test runs use the same limit. Saving a revision counts inherited examples and modules unless the update explicitly clears them with an empty list.

### Test Cases
- Create: `POST /api/v1/prompt-studio/test-cases/create`
- Bulk Create: `POST /api/v1/prompt-studio/test-cases/bulk`
- List: `GET /api/v1/prompt-studio/test-cases/list/{project_id}`
  - Query params: `page`, `per_page`, `is_golden`, `tags`, `search`, `signature_id`
  - Example response:
    ```json
    {
      "success": true,
      "data": [
        { "id": 101, "project_id": 1, "name": "Short text", "is_golden": true }
      ],
      "metadata": { "page": 1, "per_page": 20, "total": 1, "total_pages": 1 }
    }
    ```
- Get: `GET /api/v1/prompt-studio/test-cases/get/{test_case_id}`
- Update: `PUT /api/v1/prompt-studio/test-cases/update/{test_case_id}`
- Delete: `DELETE /api/v1/prompt-studio/test-cases/delete/{test_case_id}?permanent=false`
- Import: `POST /api/v1/prompt-studio/test-cases/import` (CSV or JSON payload)
- Export: `POST /api/v1/prompt-studio/test-cases/export/{project_id}` (CSV or JSON)
- Generate: `POST /api/v1/prompt-studio/test-cases/generate`

### Evaluations
- Create: `POST /api/v1/prompt-studio/evaluations`
  - Supports async run via background task
- List: `GET /api/v1/prompt-studio/evaluations?project_id=...&prompt_id=...`

### Optimizations
- Create: `POST /api/v1/prompt-studio/optimizations/create`
- List: `GET /api/v1/prompt-studio/optimizations/list/{project_id}`
- Get: `GET /api/v1/prompt-studio/optimizations/get/{optimization_id}`
- Cancel: `POST /api/v1/prompt-studio/optimizations/cancel/{optimization_id}`
- Strategies: `GET /api/v1/prompt-studio/optimizations/strategies`
- Compare: `POST /api/v1/prompt-studio/optimizations/compare`
- Status/Health: `GET /api/v1/prompt-studio/status?warn_seconds=30` - queue depth, processing count, and lease health (active, expiring soon, stale processing)

### Real-time API
- WebSocket base: `WS /api/v1/prompt-studio/ws`
- WebSocket per project: `WS /api/v1/prompt-studio/ws/{project_id}`
- SSE fallback: `GET /api/v1/prompt-studio/ws?client_id=<id>&project_id=<optional>` (text/event-stream)
  - Requires `client_id` query param; optional `project_id` to scope events

Notes
- Several endpoints also accept “simple” aliases on the base path without trailing slashes to improve client ergonomics.
- All list endpoints return a `metadata` object with `page`, `per_page`, `total`, and `total_pages`.

## Common Schemas

- ProjectCreate, ProjectUpdate, ProjectResponse
- PromptCreate, PromptUpdate, PromptResponse, PromptVersion
- TestCaseCreate, TestCaseUpdate, TestCaseResponse, TestCaseBulkCreate, TestCaseImportRequest, TestCaseExportRequest, TestCaseGenerateRequest
- EvaluationCreate, EvaluationResponse, EvaluationMetrics
- OptimizationCreate, OptimizationResponse, OptimizationConfig
  - The optimization configuration accepts MIPRO, iterative refinement, bootstrap and MCTS. See [optimization controls](#optimization-controls).

### Metrics (Prometheus)
- The status endpoint updates the following Prometheus gauges with label `backend=sqlite|POSTGRESQL`:
  - `prompt_studio_queue_depth`
  - `prompt_studio_processing`
  - `prompt_studio_leases_active`
  - `prompt_studio_leases_expiring_soon`
  - `prompt_studio_leases_stale_processing`
- Scrape via `GET /api/v1/metrics/text`.

### Idempotency
- Create endpoints (projects, prompts, optimizations) accept `Idempotency-Key` header.
- The idempotency map enforces uniqueness per user: `(entity_type, idempotency_key, user_id)`.
- Duplicate submits with the same key and user return the canonical entity without enqueuing new work.

## Quick Examples

### Create a Project
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/projects/" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "name": "Demo Project",
        "description": "Exploring prompt versions",
        "status": "active"
      }'
```

### Create a Prompt (v1)
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/prompts/create" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "project_id": 1,
        "name": "Summarizer",
        "system_prompt": "Summarize the content clearly.",
        "user_prompt": "{{text}}"
      }'
```

### Add Test Cases (Bulk)

The batch commits in request order. A nonempty name must be unique among active cases in the project and within the batch after trimming whitespace. A duplicate returns HTTP 409 and rolls back the entire batch, so you can correct the name and retry the same request. You can omit the name on multiple cases.

The caller can look up new cases inside its transaction. Other database sessions see them after commit. If a nested operation fails, the caller can still commit its earlier work. An async operation competing for an occupied SQLite connection can retry after the owning transaction finishes. Cancelling the owning transaction discards its pending changes.

```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/test-cases/bulk" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "project_id": 1,
        "test_cases": [
          {"name": "Short text", "inputs": {"text": "Hello world"}, "expected_outputs": {"summary": "Hello world."}},
          {"name": "Long text", "inputs": {"text": "..."}, "expected_outputs": {"summary": "..."}}
        ]
      }'
```

### Update Prompt (new version)
```bash
curl -X PUT "http://localhost:8000/api/v1/prompt-studio/prompts/update/12" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '{"system_prompt": "Summarize concisely.", "change_description": "Tighten style"}'
```

### Revert Prompt to Specific Version
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/prompts/revert/12/1" -H "X-API-KEY: $API_KEY"
```

### Export Test Cases (JSON)
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/test-cases/export/1" \
  -H "Content-Type: application/json" -H "X-API-KEY: $API_KEY" \
  -d '{"format": "json", "include_golden_only": false, "tag_filter": ["smoke"]}'
```

JSON and CSV exports read one snapshot of the test cases matching the requested golden and tag filters, in the same order as the project list.

Server-generated CSV files identify their rows with `tldw_csv_version` set to `tldw:2`. Every present `input.*` and `expected.*` cell contains a JSON value. A blank cell means that this case omits the field. For example, after CSV quoting is decoded, `""` is an empty string, `"123"` is a string, `123` is a number and `null` is JSON null. The `tags` cell contains a JSON array of strings, so a tag can contain a comma. Keep the version column when editing or reimporting a server export. Other `tldw:` versions return a row error. The importer ignores additional worksheet columns.

### Import Test Cases via CSV Upload (multipart/form-data)

Sample CSV (save as `cases.csv`):
```
name,description,input.text,expected.summary,tags,is_golden
Short,,"Hello world","Hello world.","smoke,basic",true
Long,"Longer passage","This is a longer passage...","A concise summary...","regression",false
```

Upload with curl:
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/test-cases/import/csv-upload" \
  -H "X-API-KEY: $API_KEY" \
  -F project_id=1 \
  -F signature_id=2 \
  -F auto_generate_names=true \
  -F file=@cases.csv;type=text/csv
```

Download a CSV template derived from a signature (fields):
```bash
curl -L "http://localhost:8000/api/v1/prompt-studio/test-cases/import/template?signature_id=2" \
  -H "X-API-KEY: $API_KEY" -o template.csv
```

The importer uses the following conventions for unversioned sheets, including the manual example and downloaded templates.

- Use `input.<field>` for inputs and `expected.<field>` for expected outputs. Values may be raw strings or JSON. JSON is parsed when present and a blank field becomes null.
- Separate multiple tags with commas (`,`). The importer splits on commas.
- `signature_id` is optional; provide when schema validation is desired.

Manual CSV column schema (conceptual JSON Schema):
```
{
  "type": "object",
  "properties": {
    "name": { "type": "string" },
    "description": { "type": "string" },
    "tags": { "type": "string", "description": "Comma-separated tags" },
    "is_golden": { "type": "boolean" },
    "input.*": { "type": ["string", "object"], "description": "Input fields; prefix with input." },
    "expected.*": { "type": ["string", "object"], "description": "Expected output fields; prefix with expected." }
  },
  "required": [ "input.*" ]
}
```

### Run Evaluation
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/evaluations" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "project_id": 1,
        "prompt_id": 12,
        "name": "Baseline Eval",
        "test_case_ids": [1,2,3],
        "config": {"model_name": "gpt-4o", "temperature": 0.2, "max_tokens": 256}
      }'
```

To record precomputed results, include a `metrics` object such as
`{"accuracy": 0.9, "custom_metrics": {"reviewed": 10}}`. The server saves a completed
evaluation and returns its ID without contacting a model provider. Retrieve it with
`GET /api/v1/prompt-studio/evaluations/{id}` or list it with
`GET /api/v1/prompt-studio/evaluations?project_id={project_id}`.

For a computed evaluation, `run_async: true` returns the running record before its test
cases finish. A subsequent read includes the stored test-run IDs and aggregate metrics.
Creation, detail and list responses include recorded public model settings. With multiple
`model_configs`, the first configuration drives execution. API key references and endpoint
overrides are excluded from the recorded settings. Older records can have null names or
descriptions.

### Compare two revisions and save a reviewed answer

In Chatbook, open **Library → Prompts → Open Prompt Studio**. Choose two saved Studio versions, enter the variables once and run Compare. Each side calls `POST /api/v1/prompt-studio/prompts/execute` with its own version ID and the same variables and model. Retry repeats the failed side with the original inputs.

For clients, `GET /api/v1/prompt-studio/prompts/{prompt_id}/lineage` lists live versions in the project and returns `metadata.family_uuid`. Enable reviewed save when `metadata.reviewed_case_capture_v1` is true. A confirmed capture is an ordinary `POST /api/v1/prompt-studio/test-cases/create` request with a `review_capture` object. For example, if version 42 assigned an owner who never volunteered, the reviewer can save this case:

```json
{
  "project_id": 7, "name": "Follow-up without an owner",
  "description": "No speaker accepted ownership.",
  "inputs": {"transcript": "We should arrange a follow-up."},
  "expected_outputs": {"response": "Unassigned"},
  "review_capture": {
    "capture_uuid": "b27fe438-9a71-4af2-93d2-bb59ad9cbd0d",
    "source_prompt_id": 42, "grading_mode": "exact_response",
    "run_inputs": {"transcript": "We should arrange a follow-up."},
    "observed_output": "Sam", "provider": "ollama", "model": "local-model"
  }
}
```

Generate a capture UUID for each confirmed draft and retry with the same body and key if the response is lost. Changed content under that key returns 409. A `human_review` case omits the reference answer. From a later version, pass its ID as `family_prompt_id` to the project case list. Get the original observed answer from authorized case detail. Rerun with `POST /api/v1/prompt-studio/test-cases/run`. Its `results[].scores` and the saved run detail distinguish an exact pass (1), an exact miss (0), and human review (null).

### Preview and score a bootstrap candidate

Send the detailed bootstrap create body to `POST /api/v1/prompt-studio/optimizations/bootstrap/preview`. Inspect `data.training_ids`, `held_out_ids`, `aliases` and `exclusions` before launching. Identical rendered requests share one vote. Conflicting expectations, ungradable cases and human-review cases appear as exclusions. When the source is a prior candidate, Studio also excludes its recorded training examples and cases that render to the same task. Launch requires at least three eligible groups.

Studio follows saved parent links across renames and removal of visible examples. It excludes prior training case IDs and equivalent rendered tasks, including aliases with new IDs. A new preview or launch returns `422 incomplete_training_provenance` if a recorded example lacks its task fingerprint or the parent chain cannot be verified back to the family root. This can happen after an ancestor is deleted. Restore the missing version if possible or choose a version with a verifiable history. Previously accepted jobs retain their frozen split.

Submit the same body and the returned `digest` as `preview_digest` to `POST /api/v1/prompt-studio/optimizations/create`. Set an `Idempotency-Key` per confirmed launch and keep it across retries. A new launch with stale evidence returns `409 preview_changed`. Reusing a key for different content returns `409 idempotency_conflict`. Retry a `503 dispatch_pending` response with the original key to recover the accepted job.

When a measured candidate uses a signature, Studio saves a separate copy of the accepted signature with that candidate. This copy appears in the project signature list. Editing the original signature leaves the candidate’s output schema unchanged. Retries reuse the same candidate and signature.

A running checkpoint can contain all the scores. Studio recommends a candidate only after successful completion. Cancellation or lost access keeps the original recommendation even if the last pair was already scored.

Read `final_metrics.held_out` on the authorized optimization detail. Each pair identifies its representative case and each side's outcome, score, reason and run ID. Only fully graded pairs count toward coverage. A zero is a valid grade. A tie, missing pair or lack of usable training examples retains the source version. Use the graded-pair count and both means to interpret the result on this particular held-out set.

### Compare a saved rewrite with and without examples

The opt-in `studio_ablation_v1` protocol measures the original, a saved rewrite, and one copy of each with the same ordered training examples. The paired `bootstrap_holdout_v1` routes remain independent. Both ablation requests require project write access.

Send a JSON body like this to `POST /api/v1/prompt-studio/optimizations/ablation/preview`. Replace the IDs with live records from one project. Both versions must belong to the same family, accept compatible inputs and have no explicit examples.

```json
{
  "project_id": 8,
  "initial_prompt_id": 18,
  "rewrite_prompt_id": 35,
  "test_case_ids": [1, 2, 3, 4, 5, 6],
  "max_examples": 3,
  "target_metric": "aggregate_score",
  "model_config": {"provider": "ollama", "model": "your-model"}
}
```

- Preview performs no inference and creates no experiment. Review `data.exclusions`, `aliases`, `training_ids`, `held_out_ids`, `skipped_training` and every pair in `examples`. Only eligible reviewed training cases supply examples. Recorded history cannot identify all manually copied text.
- Select up to 1,000 cases and 1–20 examples (default 3). At least three distinct eligible groups and one demonstration are required. The held-out count is the larger of two and one fifth of eligible groups rounded up. Six eligible groups yield two held-out cases and eight evaluations before retries. Added examples can increase input cost.
- When `ready` is true and the user has explicitly approved the displayed pairs, send the original request plus `preview_digest` from `data.digest` and `approved_examples_digest` from `data.examples_digest` to `POST /api/v1/prompt-studio/optimizations/ablation/create`. Generate one `Idempotency-Key` for that approval. Persist it with the request before sending. Avoid storing prompts, answers or credentials in recovery records.
- A successful receipt contains `data.optimization.id` and `data.job_id`. Before clearing recovery state, compare the project, baseline, cases and settings with your request. Check `data.optimization.approval` for the matching `rewrite_prompt_id`, `preview_digest` and `approved_examples_digest`. History shows summary metrics only. Open an authorized detail view for the examples and individual results. For a lost response or `503 dispatch_pending`, repeat the exact request and key. A `409 preview_changed` requires another preview and approval. Resolve an idempotency conflict before attempting a new launch. For `413 experiment_too_large`, reduce the selection or shorten the text. Frozen inputs are limited to 8 MiB. Checkpoint and report each have a 1 MiB limit.
- Read `GET /api/v1/prompt-studio/optimizations/get/{id}` and inspect `data.final_metrics.held_out`. List and receipt summaries omit examples and individual scores. Use each cell's `run_id` at `GET /api/v1/prompt-studio/test-cases/runs/{run_id}`. Verify the optimization UUID, protocol, role, case, prompt, digest, project and score before displaying the answer. A truncated prefix carries a grade computed on the full answer. Missing output or usage remains unavailable.
- Only cases graded on all four variants enter means and contrasts. Recorded input tokens, latency and cost include observation counts and never affect ranking. The interaction is the example gain on the rewrite minus the example gain on the original. A unique higher score can win only after complete, authorized publication. Ties at the top, incomplete coverage, cancellation or stale sources retain the original. Choosing a saved version is explicit.
- If an experiment loses its checkpoint, Studio stops publication. The detail endpoint returns HTTP 409 with `Experiment evidence is unavailable`. Check the stored evidence before starting another job.
- Request cancellation with `POST /api/v1/prompt-studio/optimizations/cancel/{id}`, then refresh. The two saved versions can remain visible to authorized project members after cancellation. Their names identify the experiment and role. They leave the ordinary edit history unchanged.

#### Deployment and rollback

Keep `TLDW_PS_ABLATION_ENABLED` off (default) while deploying the server and every worker that can claim Studio jobs. Confirm schema initialization, worker compatibility and recovery on each active database before enabling new submissions. Deploy Chatbook after the compatible server. During rollback disable new submissions first. Preview and fresh creation then return `503 ablation_disabled`. Keep compatible servers and workers available for authorized receipt recovery, report reads and draining or cancelling pending jobs. Preserve private snapshot storage with the database. Older builds cannot resume new SQLite experiments using the separate snapshot table.

### Optimization controls

All optimization submissions require write access to the live prompt's project and test cases from that project. If you send a project ID that does not match the prompt, the server returns HTTP 404. The base POST and both comparison routes may omit the project ID. Comparisons accept two to four distinct supported strategies and check the entire list before dispatch. A bootstrap comparison with incomplete training provenance returns HTTP 422 before any strategy starts. The same `optimize` rate limit applies to all submission routes.

For `POST /api/v1/prompt-studio/optimizations/create`, put controls in `optimization_config`. For the compatibility POST at `/api/v1/prompt-studio/optimizations`, use `config`. The comparison routes `/compare` and `/compare-strategies` accept model settings only and use each strategy's default stopping behavior.

| Strategy | Stopping behavior |
| --- | --- |
| MIPRO | `target_value` stops the run when the baseline or a candidate reaches the requested score. `early_stopping` defaults to true. `early_stopping_patience` defaults to five consecutive stalled iterations. Turning early stopping off disables the stall check and excludes patience. An explicit score target still applies. |
| Iterative | Set `early_stopping` to false to continue refining while one or two errors remain. The run still ends when there are no errors or no refinement is possible. Target and patience settings are unsupported. |
| MCTS | Enable the feature before submission. Use `early_stopping_patience` or its equivalent `strategy_params.early_stop_no_improve` for 1–50 stalled simulations. If both are supplied they must agree. Disabling this check and setting a score target are unsupported. |
| Bootstrap | The held-out evaluation determines completion. Omit early stopping, patience and score targets. |

No strategy supports a per-run USD cap. Sending `budget_limit`, including zero, returns a 4xx response before dispatch. MCTS's separate `strategy_params.token_budget` limits tokens. Account quotas continue to apply independently.

Set the MCTS token budget only in `strategy_params.token_budget` (1 to 1,000,000 tokens). A budget or stopping control on the outer request, in `bootstrap_config`, or in the model settings returns a 4xx response. Use a JSON boolean for `early_stopping`, a positive integer for patience, and a number for `target_value`. MIPRO and MCTS validate `target_metric` before creating a job. Supported metrics are `accuracy`, `f1_score`, `precision`, `recall`, `exact_match`, and `similarity`.

### Create Optimization Job
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/optimizations/create" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "project_id": 1,
        "name": "Refine Summarizer",
        "initial_prompt_id": 12,
        "test_case_ids": [1,2,3],
        "optimization_config": {
          "optimizer_type": "iterative",
          "max_iterations": 20,
          "target_metric": "accuracy",
          "early_stopping": true
        }
      }'
```

### Create MCTS Optimization Job (Canary/Flagged)
```bash
curl -X POST "http://localhost:8000/api/v1/prompt-studio/optimizations/create" \
  -H "Content-Type: application/json" \
  -H "X-API-KEY: $API_KEY" \
  -d '{
        "project_id": 1,
        "name": "MCTS Sequence Run",
        "initial_prompt_id": 12,
        "test_case_ids": [1,2,3],
        "optimization_config": {
          "optimizer_type": "mcts",
          "max_iterations": 20,
          "target_metric": "accuracy",
          "strategy_params": {
            "mcts_simulations": 20,
            "mcts_max_depth": 4,
            "mcts_exploration_c": 1.4,
            "prompt_candidates_per_node": 3,
            "score_dedup_bin": 0.1,
            "early_stop_no_improve": 5,
            "token_budget": 50000,
            "ws_throttle_every": 2,
            "trace_top_k": 3
          }
        }
      }'
```

### Subscribe to Real-time Updates (WebSocket)
```js
const ws = new WebSocket("ws://localhost:8000/api/v1/prompt-studio/ws");
ws.onopen = () => ws.send(JSON.stringify({ type: "subscribe", entity_type: "project", entity_id: 1 }));
ws.onmessage = (evt) => console.log("event", evt.data);
```

MCTS iteration payload fields (when `type = "optimization_iteration"`):
`optimization_id`, `iteration`, `max_iterations`, `current_metric`, `best_metric`, `progress`,
`strategy`, `sim_index`, `depth`, `reward`, `best_reward`, `token_spend_so_far`, `trace_summary`.

Reference payloads:
- `Docs/Examples/PromptStudio/mcts/ROLL_OUT_NOTES.md`
- `Docs/Guides/Prompt_Studio_MCTS_Guide.md`

## Access Control & Limits

- Reads require project access; writes require project write access
- SecurityConfig defines limits (e.g., max prompt length, max test cases)
- Rate limiting is applied to generation/optimization endpoints

## Notes

- Prompt updates create new versions; reverting also creates a new version
- Evaluations can run synchronously or as background tasks
- Real-time updates support both WebSocket and SSE fallback
## Metrics

Prompt Studio emits the following metrics (names, labels) and when they are updated:

- Job queue gauges/counters
  - `jobs.queued{job_type}`: updated on job create/acquire/status refresh.
  - `jobs.processing{job_type}`: updated on acquire/complete/fail/retry/status refresh.
  - `jobs.backlog{job_type}`: computed as queued - processing; updated alongside gauges.
  - `jobs.stale_processing`: aggregate gauge from lease stats.
  - `jobs.duration_seconds{job_type}`: histogram observed when a job finishes (success/failure).
  - `jobs.queue_latency_seconds{job_type}`: histogram observed on acquire (started_at - created_at).
  - `jobs.retries_total{job_type}`: increments when a job is rescheduled for retry.
  - `jobs.failures_total{job_type,reason}`: increments on terminal failure with exception type.
  - `jobs.lease_renewals_total{job_type}`: increments on each lease heartbeat renewal.
  - `jobs.reclaims_total{job_type}`: increments when a processing job with expired lease is reclaimed.

- Idempotency
  - `prompt_studio.idempotency.hit_total{entity_type}`: increments when a duplicated request (same Idempotency-Key) returns the canonical entity.
  - `prompt_studio.idempotency.miss_total{entity_type}`: increments when a new mapping is recorded for a request.

- Postgres advisory locks
  - `prompt_studio.pg_advisory.lock_attempts_total`: increments per acquire attempt on Postgres.
  - `prompt_studio.pg_advisory.locks_acquired_total`: increments when a job row is selected with `pg_try_advisory_lock`.
  - `prompt_studio.pg_advisory.unlocks_total`: increments when the advisory lock is released.

The `/api/v1/prompt-studio/status` endpoint also updates generic gauges for Prometheus scraping:
`prompt_studio_queue_depth`, `prompt_studio_processing`, and lease gauges (`prompt_studio_leases_*`),
and refreshes the per-type Prompt Studio gauges (`queued`, `processing`, `backlog`, `stale_processing`).
