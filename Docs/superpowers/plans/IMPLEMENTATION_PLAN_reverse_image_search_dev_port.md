# Reverse-image search dev port implementation plan

> **For agentic workers:** Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task by task. Record test results and decisions in TASK-16182.

**Goal:** Bring the approved reverse-image search feature from `587d428bd7` to `dev` at `2c529961e2` with its public behavior and authority checks intact.

**Architecture:** Keep one service behind three opt-in MCP tools and the matching authenticated REST operations. Adapt the feature at its media, storage, egress, governance, MCP, and application-lifecycle boundaries using the current `dev` implementations.

**Tech stack:** Python 3.12, FastAPI, Pydantic, HTTPX, SQLite, PostgreSQL, Redis, and pytest. No new dependencies.

**Spec:** `Docs/Design/2026-09-05-reverse-image-search-tools-design.md` from the source revision. The implementation delta starts at `6ea2ee76ea`.

**ADR check:** ADR required: yes. [ADR-152](../../ADR/152-reverse-image-search-authority-and-storage.md) records the existing design's durable API and storage choices for the target branch, with ADR-026, ADR-033, and ADR-090 as governing decisions and precedent.

## Global constraints

- Retain `web.image_sources`, `web.image_similar`, and `web.image_identify`, the equivalent REST routes, and the approved providers and custom v1 backend.
- Preserve default-deny backend grants, opt-in module and staging, owner-scoped `MediaFiles.id`, and current per-hop egress and approval checks.
- Preserve the 3 MiB and 16 million pixel service limits, 25-result limit, 60-second execution budget, bounded cleanup, and shared fail-closed multi-worker admission.
- Start from the feature delta. Keep `dev`'s unrelated behavior, task IDs and history. Use injected providers for tests.

## Stage 1: Baseline and source transfer

**Goal:** Verify a clean `dev` checkout and enumerate the source changes to port. **Status:** Complete.

- [x] Run the `backend-required` unit smoke in the existing Python 3.12 environment. The unchanged base passed 760 tests after supplying the build dependency in a temporary overlay.
- [x] Generate a three-way patch from `6ea2ee76ea..587d428bd7`, excluding old Backlog records, the deleted source plan, historical verification notes, and the four AuthNZ test registrations already present on `dev`. Carry the approved design as a new file.

## Stage 2: Originals and staging data

**Goal:** Retain validated image originals and preserve `dev`'s sync, standalone SQLite FTS, and migrations. **Status:** Complete.

- [x] Use `tests/Image_Search/test_image_upload.py`, `test_upload_search_integration.py`, and `tests/AuthNZ/test_image_search_staging.py` as the behavioral checks for publication, rollback, ownership, and staging.
- [x] Reconcile `media_*_models.py`, `media_db` repositories, `persistence.py`, `server_sync_processor.py`, and the storage adapters against current interfaces. Keep `dev`'s FTS implementation and add a test only for any uncovered image transition.
- [x] Allocate SQLite AuthNZ migration 114 and use current PostgreSQL migration and runtime-schema ownership. Verify database upgrade and schema readiness for both backends, including restricted PostgreSQL serving roles.

## Stage 3: Transport, admission, and tool exposure

**Goal:** Restore the exact approved REST and MCP tool contracts on the current startup, profile, and HTTP transport. **Status:** Complete.

- [x] Use `tests/Image_Search/test_acquisition.py`, `test_runtime.py`, `test_privacy.py`, and `test_admission.py` plus `test_image_search_module.py` as the focused test gates.
- [x] Reconcile `http_client.py`, `governor_redis.py`, MCP server/protocol and gateway files, router registration, and startup handlers against `dev`. The port uses the central public-source policy and authenticated scope and preserves bounded transport and strict admission.
- [x] Run the complete `tests/Image_Search` and MCP image module suite with local Redis, PostgreSQL, and controlled providers. Verify the changed HTTP, lifecycle, storage, approval, and MCP interfaces. The feature suite passed 658 tests with one optional telemetry skip. The PostgreSQL approval and FTS suite passed all 13 tests.

## Stage 4: Verification and handoff

**Goal:** Produce a reviewed, reproducible port. **Status:** Complete.

- [x] Confirm the REST OpenAPI export and committed fingerprint and path union. The exported port adds five image-search paths without removing or changing an existing path. A wheel build contains both image packages and the REST and MCP entry points.
- [x] Run scoped Ruff, formatting, compilation, Bandit, and `git diff --check`. Compare baseline findings and record the broad test reruns in TASK-16182.
- [x] Get independent review of the immutable port range and resolve findings. Record evidence and limits in TASK-16182 and include this completed plan in the implementation commit on the port branch.
- [x] Rerun the backend unit lane independently. All 760 tests passed. Verify the optional contrib trace test in a temporary dependency overlay without changing project dependencies.
