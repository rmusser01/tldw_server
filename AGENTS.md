# AGENTS.md - tldw_server Agent & Contributor Guide

Single source of truth for coding agents and contributors. Keep prose concise: whenever a recurring mistake can be caught mechanically (types, lint, ratchets, tests), encode it in code/CI rather than expanding this file.

## Repository Map

- `tldw_Server_API/app/api/v1/{endpoints,schemas,API_Deps}/` — FastAPI REST/WS routes, Pydantic schemas, dependencies
- `tldw_Server_API/app/core/` — Business logic (AuthNZ, DB_Management, RAG, LLM_Calls, Embeddings, TTS, MCP_unified, Jobs, Scheduler, Workflows)
- `tldw_Server_API/app/services/` — Background services & workers
- `tldw_Server_API/tests/` — Pytest suite (mirrors source; `tests/lint/` and `tests/CI/` hold static/CI ratchets)
- `apps/tldw-frontend/` & `apps/packages/ui/` — Next.js WebUI + shared UI package (primary client; Gradio is deprecated)
- `Helper_Scripts/{ci,checks}/` — Local CI runner, merge queue, and static guardrails
- `Docs/{ADR,Design,Development,superpowers}/` — ADRs, design specs, plans, and CI gate docs
- `tools/backlog-py/` — Repo-owned Backlog.md CLI (`ADR-059`)

## Environment & Common Commands

Always activate the project venv before running Python tools:

```bash
source .venv/bin/activate
python -m uvicorn tldw_Server_API.app.main:app --reload
python Helper_Scripts/ci/run_local_ci.py --fast          # compileall, guards, ruff/mypy, Bandit, changed tests
python -m pytest -m "unit" -v
```

### AuthNZ PostgreSQL Fixture
- `tldw_Server_API/tests/AuthNZ/conftest.py` provisions a per-test Postgres DB via `isolated_test_environment`.
- Tests auto-start Dockerized Postgres unless `TLDW_TEST_NO_DOCKER=1`; set `TEST_DATABASE_URL` (or `TEST_DB_*`) to reuse an existing cluster.
- Skip Postgres-dependent tests only when the fixture reports Postgres unavailable; never roll your own DB setup.

## Mechanical Gates (Trust Pyramid)

Rely on deterministic checks first; do not bypass or weaken them:

| Surface | Gate / Command | What It Enforces |
| --- | --- | --- |
| Backend inner loop | `python Helper_Scripts/ci/run_local_ci.py --fast` | `compileall`, repo guards, suppression/TODO guard, Bandit on changed files, changed tests |
| Python static ratchets | `Helper_Scripts/ci/check_python_static_ratchet.py --tool {ruff,mypy}` & `Helper_Scripts/ci/static_lint_suite.py --run` | 0 new `ruff`/`mypy` errors; pure-AST architectural & tenant-isolation ratchets (`ADR-324`) |
| Python suppressions & TODOs | `Helper_Scripts/checks/guard_python_suppressions_and_todos.py` | No bare `# noqa`/`# type: ignore`/`# nosec` without code+reason; no `TODO`/`FIXME` without `TASK-N`/`#N`/`ADR-N` |
| Frontend lint & monoliths | `cd apps/tldw-frontend && node scripts/check-shared-hooks.mjs` | ESLint boundaries, React hooks, `no-explicit-any` ratchets, `-- <reason>` disables, tight `frozenUiFiles` ceilings (`ADR-325`) |
| Frontend strict TS | `bunx tsc --project tsconfig.strict.json` & `node scripts/check-strict-ts-ratchet.mjs` | Strict shared security/storage utilities + `strict: true` on all newly added frontend TS/TSX files (`ADR-325`) |
| Security (Bandit) | `python -m bandit -r <touched_paths> -f json -o /tmp/bandit_<task>.json` | Zero new security findings in touched Python code |

## Architectural Judgment Guides

### Scheduler vs Jobs
- Use **Jobs** for user-visible work or anything needing admin/ops visibility (pause/resume/drain, retries, quotas, RLS, cross-domain queues, `WorkerSDK`). Default choice for new user-visible features.
- Use **Scheduler** for internal orchestration with task dependencies, idempotency keys, and `@task` handlers (Workflows, Watchlists).
- Recurring schedules: APScheduler enqueues into whichever backend fits (Workflows: APScheduler → Scheduler; Reading Digest: APScheduler → Jobs).

### Core Engineering Standards
- Route all database access through `tldw_Server_API/app/core/DB_Management/` abstractions (no raw SQL in endpoints; per-user content DBs live under `Databases/user_databases/<user_id>/`).
- Prefer composition/DI over singletons, explicit data flow, Loguru (`from loguru import logger`), parameterized SQL, and secrets in `.env` (never logged).
- Keep comments focused on *why* non-obvious invariants exist—never write excuse comments to justify hacks or workarounds around broken boundaries.

## Process

### 0. Backlog.md Task Tracking
Every change to repository files (code, tests, docs, config, scripts, agent instructions) requires an associated Backlog.md task **before** file edits begin. Read-only investigation needs no task; if it turns into edits, create/find a task first.

Use `backlog-py` (`tools/backlog-py`, [ADR-059](Docs/ADR/059-backlog-py-task-editor-cutover.md))—run as `PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd <repo> ...` (or `pip install -e tools/backlog-py` → `backlog-py`; never install as `backlog`).

**Do not** use the Node `backlog` CLI or Backlog.md MCP server to create/edit tasks (they write non-canonical markers rejected by `test_backlog_task_format_ratchet.py` and the `backlog-task-format` pre-commit hook). Do not hand-edit task files unless explicitly approved by the user.

- Search first (`search "query" --plain`, `task list --plain`, `task <id>`, `board`) to avoid duplicates; one task per reviewable unit of work.
- Create: `task create "Title" -d "Why and what" --ac "Criterion" -l label1,label2 [--dep TASK-1] [--id TASK-N]`
- Edit: `task edit <id> -s "In Progress" --check-ac N --append-notes "..." --final-summary "..." --ref <path>`
- Renumber duplicates: `task renumber "<path>" --id <new_id>`
- Repair format: `task normalize [--check] [path...]`
- `task create` allocates above local tasks, `origin/dev`, and open PRs (`TASK-15000..15281` reserved per [ADR-084](Docs/ADR/084-backlog-task-ids-unique-checked-on-every-pr.md)). If `origin/dev` or `gh` warns on stderr, verify the highest ID before pushing:
  ```bash
  git fetch origin dev --quiet
  { git ls-tree -r --name-only origin/dev backlog/; gh pr list --state open --limit 500 --json files --jq '.[].files[].path'; } \
    | sed -nE 's|^backlog/.*task-([0-9]+)[ .].*|\1|p' | sort -n | tail -1
  ```
- Commit Backlog.md task changes with the related work.

### 0a. Architecture Decision Records
For substantial specs, plans, and PRs, check `Docs/ADR/README.md` (following `.agents/skills/adr-assessment/SKILL.md`) and record `ADR required: yes/no`, ADR path when applicable, and a one-sentence reason in both the Backlog task and spec/plan/PR. Accepted ADR rationale is immutable except supersession metadata—changes need a new ADR.

### 1. Planning & Staging
Break complex work into 3–5 stages in a uniquely named file `IMPLEMENTATION_PLAN_<short_task_slug>.md` (or under `Docs/superpowers/{specs,plans}/`). Update stage status as you progress; remove only your own temporary plan file when finished.

### 2. Implementation Flow & 3-Attempt Stop Rule
Flow: **Understand** (find 2–3 similar implementations) → **Test (red)** → **Implement (green)** → **Refactor** → **Verify** → **Commit**.

**Maximum 3 attempts per issue, then STOP:** document what failed and exact errors, inspect 2–3 existing patterns, question the abstraction level, and try a genuinely different angle.

## Quality Gates & Merging

### Definition of Done
- [ ] Tests written and passing (unit, integration, or property-based where applicable; deterministic)
- [ ] Mechanical gates pass (`run_local_ci.py --fast` / frontend `check-shared-hooks.mjs` & `tsc` / Bandit 0 new findings)
- [ ] **Runtime Verification Evidence** captured for touched surfaces (exact test command/counts, live `TestClient`/curl output for API changes, or Playwright assertion/screenshot for UI changes)
- [ ] AI-generated PRs include a human-written `Change summary` explaining both *what* changed and *why*
- [ ] Backlog task updated with status, ADR check, verification results, and final summary

### AI-Generated PR Merge Gate
For PRs materially authored by AI, merge is blocked unless the human requester writes a `Change summary` in their own words explaining both what changed and why those implementation choices were made (no diff recaps or pasted AI text). Canonical policy: `Docs/superpowers/AI_GENERATED_PR_CHANGE_SUMMARY_POLICY_2026_04_17.md`.

### Merging into `dev`
`dev` requires checks on an up-to-date head, so merges are serial. Check `gh variable get MERGE_QUEUE` first:
- **`on`:** land PRs only by arming auto-merge once reviews settle (`gh pr merge <n> --auto --merge`) and leave the PR alone (note: `--auto` may merge immediately if already eligible; verify queue state first). Never rebase, update, `--admin`, or hand-merge an armed PR—disarm (`gh pr merge <n> --disable-auto`) before pushing more work, then arm again. Never hand-dispatch a required gate to unblock a PR.
- **Batching (`gh variable get MERGE_QUEUE_BATCH` is `on`):** never push to, rebase, merge, close, or mark ready the draft batch PR or any `queue/` branch. A `batch-solo` comment means the PR is now queued solo; take no action.
- **unset, `off`, or `dry`:** rebase only the PR about to merge, wait for required checks, then merge.

Details: `Docs/Development/CI_REQUIRED_GATES.md`.

### Hard Prohibitions
- **NEVER** use `--no-verify` to bypass commit hooks.
- **NEVER** disable tests instead of fixing them.
- **NEVER** add unreasoned `# noqa`, `# type: ignore`, `eslint-disable`, bare `# nosec`, or unreferenced `TODO`/`FIXME` comments.
- **NEVER** claim completion without running verification commands and confirming their output.
