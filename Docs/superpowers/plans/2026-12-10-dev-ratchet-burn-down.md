# Dev ratchet burn-down (TASK-13950.231) Implementation Plan — Revision 3

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. One task = one PR = one implementer + one clean review + one merge.

**Goal:** Every code ratchet in `tldw_Server_API/tests/lint` and every rag-pipeline lane test passes on `dev`, at both the dev base and the release base (`origin/main`), so the next dev→main release PR is not blocked.

**Architecture:** 21 small PRs, each one linear branch off `origin/dev`. Each PR fixes code for one ratchet or one tight group, and makes only the baseline edits its own fix forces (a stale row, a count that fell, a net-zero move). Each PR states which ratchet test ids go from red to green. PRs are ordered only where they share a baseline row or a heavily edited file; everything else runs in parallel, and a later PR rebases.

**Tech Stack:** Python 3.12, pytest, the AST ratchets under `tests/lint` (`_ceilings.py` JSON ceilings, `layering_baseline.txt`, `db_management_logic_imports.txt`, `Helper_Scripts/ci/scope_predicate_baseline.txt`), and `config_sections.precedence.resolve`.

**Spec:** `Docs/superpowers/specs/2026-12-10-dev-ratchet-burn-down-triage.md` and `Docs/superpowers/specs/2026-12-10-dev-ratchet-burn-down-rulings.md` (rulings 1-17, binding). The plan was independently reviewed, dry-run, and its Revision 2 re-reviewed; those working notes are not committed, and the `[rv …]`, `[dr …]` and `[rr …]` tags name their findings. This plan was checked against origin/dev **f6e5b560f1**.

## Revision 3 changes

These are fixes from the re-review, tagged `[rr …]` in the text. Line numbers are for this file.

| Finding | Resolution | Plan lines |
|---|---|---|
| rr B-1 | R5 also moves the pure `derive_slot_status` to `core/DB_Management/vn_asset_slot_state.py`. It repoints VNAssetPacks_DB.py:25, VN_Assets/service.py:62 and tests/VN_Assets/test_state_machine.py:2-4, and drops the name from `VN_Assets/__init__.py` (20, 34). It deletes the layering row `core.DB_Management -> core.VN_Assets`, which falls to 0. dbm then stays at dev's 11, all of them R4's. Also: `VNAssetApprovalFile` is a type alias (models.py:14) | L237, L447, L448, L453, L456 |
| rr NA-1 | Ruling 16. The R7b closer awaits `bounded_daemon.await_bounded_daemon_with_timeout(..., pool=STREAM_CLEANUP_DAEMON_POOL)`, retrying capacity errors until a 50 ms deadline, so the close has finished or timed out before `aclose()` returns. Two pin tests. The fire-and-forget text is removed | L82, L532, L543, L551 |
| rr m-1 | The R6b test keeps the provider real and patches `runner_client.get_runner_client` with a recorder: unauthenticated gives 401 (WS 4401) and no record; authenticated gives exactly 1. Only route bodies are converted; helpers and `acp_multiplex.py:26`'s imports stay | L478, L484 |
| rr m-2 | R7c adds the 3 test imports of `users_own_key_credentials` to its list and to G4 | L578, L584 |
| rr m-3 | Ruling: R7a's resolver goes to `core/Sandbox/workspace_root_resolver.py`, not `core/MCP_unified/`, whose `__init__` eagerly loads 151 modules | L506 |
| rr m-4 | Shared-file list completed: vn_assets.py, media/listing.py, evaluations_embeddings_abtest.py, flashcards.py, test_rag_agentic_api.py and test_rag_stream_parity.py | L250 |
| rr m-5 | R11's G4 adds `VN_Assets/`. R7a passes the preflight provider as a per-request `storage_quota_service.get_storage_service` lookup. R2a's NoteStore wording is fixed (`self._ctx.db._fetch_note_clipper_document_row`, looked up at call time) | L344, L514, L521, L743 |

## Revision 2 changes

Tags in brackets (`[rv I1]` for the review, `[dr B1]` for the dry-run) mark each fix in the text, so `grep -n '\[rv I1\]'` finds it. The line numbers are for this file.

| Finding | Resolution | Plan lines |
|---|---|---|
| rv I1 / dr m5 | R2a names `create_question` as a caller, makes the store method public `insert_question_row`, names the 3 new stores and their wiring, routes `_deserialize_row_fields` through `ctx`, and widens G4 to the quiz, study-assistant and writing tests | L334 |
| rv I2 | Both `hasattr` probes (writing.py:1546, character_chat_sessions.py:8244) are named; each probes the store, and each gets a spy test | L347, L371 |
| rv I3 | R6b gives the runner a lazy provider (`Depends(acp_runner_factory)`), so dependency resolution starts nothing; the service parameter goes after `user`; a 401-before-start test per route family | L474 |
| rv I4 | R7a injects the `admin_system_ops_service` module, read at call time; adds the 4 Admin tests and the 9 test constructions | L501, L518 |
| rv I5 / dr m10 | The BYOK helpers move as their own PR, R7c, with module-attribute lookups and every patch repointed. The stream closer (superseded by rr NA-1) awaits a bounded close on LLM_Calls' `STREAM_CLEANUP_DAEMON_POOL`. The R5 stop rule is copied into R7a/R7b/R7c | L529, L531, L555 |
| rv I6 / dr B1 | Ruling 8 applied. The code shows plain dicts are not enough: the DB uses `with_default_chunking()`, model equality inside the idempotency transaction, `.arms`/`.queries` and `model_dump_json()`. So the 2 pydantic-only modules move whole into `core/DB_Management/`, with no shim; an import-line edit in api/v1/schemas is not a model change | L423 |
| rv I7 / dr I5 | R11 renames the llamacpp local `get_metrics` → `metrics_fn`: a false positive, not `Depends` | L727 |
| rv I8 / dr I1 / dr I2 | Ruling 10: `--tighten` is run only to read values. Restore with `git checkout -- <file>` and hand-edit own rows. No `git checkout -p` anywhere. R10a edits 15 rows, R10b 3 | L76, L698 |
| rv M1 | manager.py has 6 sites; expect 119 | L240, L595 |
| rv M2 | 22 added lines (13 hub, 9 runner); convert until ≤ 49 | L478 |
| rv M3 / dr I7 | R7a edits `core.MCP_unified -> services` 11 → measured (expect 8) and deletes `core.CodeGraph -> services`; G5 widened to `-- tldw_Server_API`; the in-app MCP tests are added to G4 | L95, L506 |
| rv M4 | Ruling 14: both sides casefolded through `normalize_keyword_identity`; a pin test | L318 |
| rv M5 / dr I3 | RL adds a recording-fake test that calls `run_retrieval` directly, with state ≠ rcfg; the PR body states the effect (tuning requests set top_k/alpha explicitly and no depth mode) | L276, L295 |
| rv M6 | Ruling 13: the batch row admits the kwargs-shim seam (the batch path still calls `unified_rag_pipeline`, R17), with that reason named | L279 |
| rv M7 | R11 adds the seam to Env_Vars.md:15, refreshes Published, and joins the Env_Vars.md queue | L248, L735 |
| rv M8 | R11 uses the existing lazy provider `await _storage_service()` at vn_assets:1811 | L728 |
| rv M9 / dr m14 | Paths corrected; R1's scope test moves to `test_security_audit_store.py` | L325, L659, L673 |
| rv M10 | R8b uses two single-key raw accessors, and the `or` chain stays at the call site, which keeps first-non-empty and whitespace semantics | L621 |
| rv M11 | Skills/ added to G4; `_get_cached_skills_service` moves with the provider; the validator gets no re-export (its 3 users repoint) | L530, L546, L549 |
| rv M12 | Ruling 12: Step 0 (controller) installs flashrank and runs test_rag_profiles before RL; if red, RL owns it | L168 |
| rv M13 | R4's PR body says the lazy import is a real import-time cut that the dbm ratchet's documented limit relies on | L414 |
| rv M14 / dr m8 | R6a imports only the 2 used functions, deletes the caller-less `register_session_event_bus`, and drops the unused `SessionEventBus` import | L463 |
| rv M15 | R11 adds a production case without ALLOW_HTTP_DEV | L734 |
| rv M16 | R6b's mutation check runs under `--timeout=60` and records fail vs hang | L495 |
| dr I4 | R8b drains via `Depends(get_pty_session_manager)` (the provider exists at workspaces.py:2942) and a module-attribute `SubagentWorktreeService` | L629 |
| dr I6 | Ruling 11: R11 owns the vn_assets sites, including the test_portability_api vn_assets patches, and lands before R9c | L196, L728 |
| dr m1 | RL drops the now-unused `RetrievalConfig` import | L265 |
| dr m2 | Lane lines 349-419 (pytest) and 420-512 (check); set `RUNNER_TEMP` | L305 |
| dr m3 | RL step 1 needs the Postgres env, or restricted_postgres skips | L283 |
| dr m4 | RL adds a thread-ident test for auto/detect vs explicit modes | L277 |
| dr m6 | R2b deletes the TYPE_CHECKING stub (ChaChaNotes_DB.py:1124) and names the studio-service tests | L369, L378 |
| dr m7 | R5 moves cloze whole (with `InvalidClozeFront`) | L441 |
| dr m9 | R7a's new VN statement is `preflight.py:23 storage_quota_service` | L514 |
| dr m11 | Accepted: 6 sites/119, two-key → R8b, R8a import smoke. **Rejected in part:** `git grep -n 'os.getenv(' -- …/media/file.py` at f6e5b560f1 prints lines **84 and 86**, not 83/85, so the plan keeps 84/86 | L594, L611, L612 |
| dr m12 | `_CHILD_ENV_KEYS` hoisted to module level | L625 |
| dr m13 | Order R8a → R9c (persona.py:3577-3579 is one function) | L196 |
| dr m15 | The first-red note; `Flashcards/test_adr144_srs_lifecycles.py`; a narrowed llamacpp test list; the seam added to the outside-production e2e test | L731, L743 |
| dr m16 | Shared-file note: R1 and R10b both edit `core/MCP_unified/tests/test_watchlists_module.py`, in different functions | L253, L716 |

## Global Constraints

- Read and branch from `origin/dev` only: `git switch -c ratchet/<id>-<slug> origin/dev` in one reused worktree. Keep history linear. Rebase plus `git push --force-with-lease` is allowed on these branches until the PR is armed, and never after.
- Fix code, not baselines. A baseline edit is allowed only for a stale entry, a count that fell (lowered to the measured value), or a move that nets zero across its source and destination rows, with both numbers in the PR body (ruling 5). Each PR edits only the rows named in its task (see "Baseline rows by PR"). The only pre-ruled raise is R8a's `core/Sandbox/service.py` 25→27 (rulings 2, 7). Any other raise: stop and report.
- **Reading and writing baselines (ruling 10)** [rv I8] [dr I1] [dr I2]:
  1. Run the ratchet's `--tighten` (or its test) only to read measured values: `git diff -U0 <baseline>` shows them.
  2. Restore the file with `git checkout -- <baseline>`.
  3. Hand-edit only your own rows, in place, keeping the file's format.

  Never commit a `--tighten` rewrite. Never use `git checkout -p`.
- **Ruling 16: a ratchet fix does not change behaviour** [rr NA-1]. These are the only intended changes; each is ruled or is the defect the ratchet exists to remove, and each has a pin test and a line in its PR body:
  - RL `state.top_k`/`hybrid_alpha` (the MUTATED_PARAMS pin) and claims mode resolution back inline for explicit modes (restoring the pre-30aca3dea2 behaviour);
  - R1 blank `user_id` no longer reads every audit row, and keyword tags compare by casefold (ruling 14);
  - R11's webhook loopback gate (owner ruling 1).

  Reviewers reject any other behaviour change, including a lazy action made eager or an awaited one made fire-and-forget.
- **Headroom.** At the release base, `reasonless_bumps` applies "a raised ceiling may not sit above the code" to every ceiling baseline that exists at main: `function_size`, `charactersragdb_surface`, `endpoint_getter_calls`, `test_mode_branch`, `direct_llm_adapter_calls`, `global_statements` and `api_deps_module_state`. So a PR that shrinks a counted thing lowers its row in the same PR. G2 catches a miss.
- PRs target `dev` and are armed with `gh pr merge N --auto --merge`. Never merge directly, and never use `--admin`. Arm at most one PR per shared file at a time (see "Baseline rows by PR"), rebasing before arming.
- Backlog edits go through `tools/backlog-py` only. Run `python Helper_Scripts/ci/check_backlog_task_ids.py` after every rebase.
- Each PR body carries: the local test evidence (ADR-106); the ratchet messages before and after; every baseline row changed, with its before/after numbers and reason; and a "## Change summary" section recording the owner's TASK-13950 waiver.
- Run a clean-subagent review on the local range before opening the PR. `python Helper_Scripts/ci/test_quality_triage.py --enforce` must exit 0. Never raise its baseline.
- Disk: no pytest under 100 GiB free. One pytest at a time, with `-n` at most 2. Use `--basetemp "$TMPDIR/r-<id>" -p no:cacheprovider`, and delete the basetemp afterwards. Never `git stash`.
- Mirrored docs (`Docs/Operations/Env_Vars.md`): run `Helper_Scripts/refresh_docs_published.sh` and commit the `Docs/Published` diff in the same PR.
- **Moved or removed symbols:** `git grep -w <name> -- tldw_Server_API`, which covers app code, the in-app `tests` packages and `tests/`. Run every test hit [dr I7]. **Stop rule** (R5, R7a, R7b, R7c): if a move drags in more than the task names, stop and report; never raise a row to finish.
- No new `tests/<Dir>/`. New tests go in the existing files each task names.

**Standard run (`$PT`)**:
`for k in $(env | awk -F= '/_API_KEY=/{print $1}'); do unset "$k"; done; export PYTHONPATH=. TEST_MODE=true DISABLE_HEAVY_STARTUP=1 PYTHONHASHSEED=0 HTTP_PROXY=http://127.0.0.1:9 HTTPS_PROXY=http://127.0.0.1:9 NO_PROXY=localhost,127.0.0.1; PT="python -m pytest -q -rf -p no:cacheprovider --basetemp $TMPDIR/r-<id>"`.

Postgres-backed tests also need the local cluster in `POSTGRES_TEST_HOST`/`_PORT`/`_USER`/`_PASSWORD`/`_DB` (or `TEST_DATABASE_URL`). Without it they skip, and a skip counts as missing evidence.

**Gates every task ends with** ("Gates" below means all of these):
- **G1 lint gate:** `$PT tldw_Server_API/tests/lint` on the branch base and on the branch head. The head's failing ids and `E` lines must be the base's set minus what this task clears, with nothing new.
- **G2 release-base reasons:** `BACKLOG_TASK_FORMAT_BASE=origin/main $PT tldw_Server_API/tests/lint -k carry_a_new_reason`. Nothing new against the base run.
- **G3:** `python Helper_Scripts/ci/test_quality_triage.py --enforce`, which must exit 0.
- **G4:** the task's behaviour tests, all passing.
- **G5:** for moved or removed symbols, every `git grep -w` hit across `tldw_Server_API`, run.
- **Import smoke** (tasks that move imports): `python -c "import tldw_Server_API.app.main"`, plus `python -c "import <module>"` for each touched module, each in a fresh process.

## Review Focus

These are the five ways a ratchet "fix" can change real behaviour. Every reviewer of every PR checks them.

1. **Moved imports change import order or side effects** (R4, R5, R6a, R7a, R7b, R7c). An import moved into a function, or a module moved down a layer, changes what loads and when. A registry that moves must stay one object. Pinned by:
   - the import smoke;
   - R4: `Watchlists/test_watchlists_template_store.py`, `Collections/test_collections_schema_bootstrap.py`, `AuthNZ/unit/test_profile_user_write_guard.py`;
   - R6a: `Agent_Orchestration/test_fleet_supervisor_horizon3.py` and `Agent_Client_Protocol/test_acp_websocket.py`, which share one bus between the runtime and the consumers;
   - R7a: the Admin tests that patch `admin_system_ops_service` privates;
   - R7c: the BYOK tests that patch the own-key helpers.
2. **`Depends` replacing a getter call** (R6b, R8b, R11). A dependency runs on every request, before body validation, and ignores `monkeypatch.setattr(endpoint, "<getter>", fake)`. Pinned by:
   - side-effecting getters get a lazy provider (R6b's runner) or keep their existing lazy provider (R11's vn_assets);
   - the service parameter goes after `user`;
   - converted tests use `app.dependency_overrides`;
   - one mutation check per converted test file, under `--timeout=60`;
   - R6b's 401-before-start test.
3. **Monkeypatch drains that make a test vacuous** (RL, R6b, R7c, R8b, R9a–c, R11). Patching `home.y` does nothing if the code bound `y` with `from home import y`. Pinned by these rules:
   - each drained patch targets the module the code resolves the name through at call time (change the code to `home.y(...)` where needed);
   - one stub-removal check per drained test file, recorded in the PR: remove one fake, the test must fail;
   - none of the counter's documented escapes (a fixture-supplied module, a helper's return value, builtin `setattr`, `patch.dict`).
4. **Function splits changing exception or transaction scope** (R2a, R10a, R10b). Pinned by these rules:
   - a moved or extracted function takes the caller's `conn`/cursor/backend and runs in the same transaction, in the same statement order;
   - no new `try/except`, and no narrowing or widening of an existing one;
   - an early `return` becomes a returned value the caller checks;
   - never join lines or delete comments or docstrings to fit a ceiling.

   Tests: the Collections bootstrap, owner and postgres bootstrap tests; `Evaluations/test_rag_pipeline_runner.py`; `RAG_NEW/integration/test_rag_agentic_api.py`; `RAG_NEW/unit/test_agentic_chunker.py`; and R2a's quiz, study and writing tests.
5. **Env reads moved to typed sections changing precedence or defaults** (R8a, R8b). Pinned by the raw-accessor convention: a single key per accessor, a live read, blank kept, `None` when unset. Each call site keeps its own default, parse and `or` chains. Each accessor gets an unset / blank / value test in `tests/Config/test_config_sections_typed_loaders.py`. `tests/Config/test_config_resolver_characterization.py` stays unchanged and green.

## Findings that change the triage

1. **Lane, retriever leak.** `test_knowledge_qa_live_regressions` ×6 and `test_restricted_postgres_media_retrieval` ×2 share one root cause. `rag_unified._sync_retriever_overrides_to_pipeline` (rag_unified.py:695-714, called at 1631 and through `streaming_executor` 788-793) copies a test's patched `rag_unified.MultiDatabaseRetriever` into `unified_pipeline`, outside monkeypatch's undo. The leaked `m1` document is `FakeRetriever` from `test_rag_strict_extractive_nli_api.py`. The review verified that the shim is a production no-op (ruling 6): `unified_pipeline.py:832-857` binds the same class, and no app code writes either attribute.
2. **Lane, post_verifier.** 5 failures trace to 30aca3dea2, which moved `resolve_claims_strategy_mode` onto the loop's default executor (`extractor_registry.py:186`). The test saturates that executor on purpose. The 2 hangs are decided by RL step 6.
3. **Lane, flashrank (ruling 12).** `test_rag_profiles…flashrank` fails locally, and flashrank is a core dependency missing from the venv. Step 0 decides whether RL owns it.
4. **Layering and dbm rows.** New pairs and fixes that remove exactly the growth need no baseline edit; a row is lowered only when a fix goes below it. No dbm offender is in the baseline. The new persistence→domain statements are exactly these 10: Evaluations ×3 (`embeddings_abtest_schemas` and `recipe_evidence` in Evaluations_DB; `synthetic_eval_schemas` in synthetic_eval_repository), Flashcards ×2 (`cloze`, `export_formats`), Persona ×1 (`state_documents`), Prompt_Management ×1 (`prompt_export_files`), VN_Assets ×2 (`constants`, `models`), VN_Platform ×1 (`generation_profiles`).
5. **dbm, AuthNZ root.** `evaluation_ledger_schema.py` holds 4 constants, and any `core.DB_Management` module closes the cycle. Their home is `core.Security`.
6. **dbm, template_store root.** template_store loads DB code only because `core/Infrastructure/__init__.py` eagerly imports `circuit_breaker` → `Circuit_Breaker_Registry_DB`. A lazy `FileLock` import fixes it; caller injection would change when seeding runs.
7. **ChaCha private reaches.** The public equivalents are `ctx.utc_now_iso()` and `ctx.new_uuid()`.
8. **ChaCha surface.** `savepoint_transaction` (20 app callers) stays; moving the other 5 new methods gives `methods` 294.
9. **Sandbox DOCKER resolves to (c), per ruling 7.**
10. **Cache getters.** A net-zero move (ruling 5), because `get_cache_client()` probes Redis.
11. **media/file.py.** `config_sections.auth.jwt_secret_key_env()` and `single_user_api_key_env()` replace the two fallbacks exactly.
12. **New readers of existing keys** go through one accessor each (R8a).

## rag-pipeline lane triage (release-only, backend-required.yml:285-514)

The lane runs serially, with `--timeout=180`, a 20-minute job timeout, and a Postgres service. It fails on any listed file with no passing case, or on any skip. It is not on main yet, so the release PR is its first run.

| Lane failure | Root cause | Disposition |
|---|---|---|
| `RAG_NEW/unit/test_rag_pipeline_types.py` ×3 | #4103 runtime fields on neither the shim signature nor the request schema | RL |
| `RAG/test_knowledge_qa_live_regressions.py` ×6 | retriever leak | RL |
| `RAG/test_restricted_postgres_media_retrieval.py` ×2 | retriever leak | RL (needs the Postgres env) |
| `RAG_NEW/unit/test_post_verifier.py` ×5 | 30aca3dea2 offload | RL |
| `RAG_NEW/unit/test_post_verifier.py` ×2 hang | probably the same | RL step 6: fold, or TASK-16154 (release blocker) |
| `RAG_NEW/unit/test_rag_profiles.py` flashrank ×1 | local venv lacks the core dependency | Step 0 (ruling 12): if red with flashrank installed, RL owns it |

## Step 0 (controller, before RL starts) [rv M12]

- [ ] Install the declared core dependency into the shared venv: `uv pip install --python .venv/bin/python 'flashrank>=0.2.0'` (latest stable allowed by pyproject.toml:147).
- [ ] At origin/dev, run `$PT tldw_Server_API/tests/RAG_NEW/unit/test_rag_profiles.py`.
  - If it passes, record that and close the item.
  - If it fails, give the failure text to RL's implementer; RL adds a root-cause step for it before step 7.

## PR map

| PR | Contents | Ids turned green | Size | Waits for (reason) |
|---|---|---|---|---|
| RL | rag lane, RAG pins, `state.top_k`, claims mode resolution | L14-L16; lane ×16 (+2, +flashrank per Step 0) | 15 files, ~170 lines | Step 0 |
| R1 | unmoderated, scope, keyword | L11, L12, L17, L21 | 11 files, ~45 lines | — |
| R2a | 5 methods into 1 existing + 3 new stores; reaches via ctx; writing probe | (L2 partial) | ~10 app + 2 test files, ~280 lines moved | — |
| R2b | delete 10 delegations, repoint; settings probe; stub | L2 | ~10 app + ~13 test files, ~80 lines | R2a (same class body, surface rows) |
| R3a | callers: chat, chatbook, sync, citations | (L1 partial) | 5 app files, ~45 sites | R2b (callers change) |
| R3b | callers: persona, notes, agent, in-app test | L1 | 8 app files, ~35 sites | R2b |
| R4 | dbm cycles; `claims_pagination`/`reminder_schedule` → core.Utils | L4 | ~13 files, ~70 lines | — |
| R5 | 10 persistence→domain statements by module moves, plus `derive_slot_status` | (L13 partial; L4 unchanged) | ~38 files (mostly import lines), ~140 lines | — |
| R6a | ACP event-bus registry → core | L3 | 5 files, ~70 lines | — |
| R6b | ACP getters → `Depends` (lazy runner provider) | (L5, L18 partial) | 2 app + 16 test files, ~240 lines | R6a (same endpoint file) |
| R7a | core→services: Admin_Webhooks, File_Artifacts, MCP resolver, VN preflight | (L13 partial) | ~25 files, ~150 lines | — |
| R7b | services→schemas validator, LLM_Calls→Chat closer, 2 endpoint pairs | (L13 partial) | ~12 files, ~90 lines | — |
| R7c | BYOK own-key helpers → core (services→API_Deps) | L13 (once R4, R5, R6a, R7a, R7b have also landed) | ~6 app + ~15 test files, ~80 lines | — |
| R8a | env reads + docs (all but PTY), Sandbox (c) | L7 (L6, L8 partial) | ~20 files, ~170 lines | — |
| R8b | PTY env + docs + workspaces drain | L6, L8 | ~8 files, ~110 lines | R8a (Env_Vars.md, accessor test file) |
| R9a | drain: media | (L5 partial) | 6 test files + endpoint lookups, 23 sites | — |
| R9b | drain: evaluations, vectors, embeddings, prompt_studio, feedback, setup | (L5 partial) | ~11 test files, 40 sites | — |
| R9c | drain: the rest + audio_presets stale | L5 (after RL, R6b, R8b, R9a, R9b, R11) | ~17 test files, 34 sites | R8a (persona.py function), R11 (test_portability_api) [dr m13] [dr I6] |
| R10a | function trims + 15 hand-edited rows | L10; release-only headroom | 6 files, ~40 lines | — |
| R10b | function splits ×5 | L9 | 5 files, ~150 lines moved | — |
| R11 | getters, cache move, vn_assets drain, Admin_Webhooks (b), test-mode and seam rows, Env_Vars seam list | L18 (after R6b), L19, L20 | ~14 files, ~110 lines | — |

Ruling 9: no layering row is shared, so R4, R5, R6a, R7a, R7b and R7c run in parallel; the later PR rebases. R10a and R10b edit distinct function_size rows, so they also run in parallel. The remaining orderings exist only for a shared file or a changed caller, with the reason given in the table.

Ratchet ids, all `tldw_Server_API/tests/lint/`:
- L1 `test_charactersragdb_delegated_callers_ratchet.py::test_delegated_callers_do_not_grow`
- L2 `test_charactersragdb_surface_ratchet.py::test_charactersragdb_surface_does_not_grow`
- L3 `test_core_to_api_import_boundary.py::test_core_to_api_imports_only_fall`
- L4 `test_db_management_logic_imports.py::test_db_management_imports_of_db_loading_modules_only_fall`
- L5 `test_endpoint_monkeypatch_ratchet.py::test_endpoint_patches_do_not_grow`
- L6 `test_env_read_ratchet.py::test_env_reads_do_not_grow`
- L7 `test_env_read_ratchet.py::test_moved_shared_keys_are_read_only_in_config_sections`
- L8 `test_env_vars_docs_ratchet.py::test_every_env_name_is_documented_allowlisted_or_baselined`
- L9 `test_function_size_ratchet.py::test_functions_stay_under_their_ceilings`
- L10 `test_function_size_ratchet.py::test_route_handlers_stay_under_their_ceilings`
- L11 `test_keyword_identity_ratchet.py::test_keyword_normalization_only_decreases`
- L12 `test_keyword_identity_ratchet.py::test_the_ratchet_rejects_a_seeded_violation` (clears with L11)
- L13 `test_layering_contract.py::test_imports_follow_the_layering_contract`
- L14 `test_rag_pipeline_structure_pins.py::test_mutated_parameters_are_never_read_from_rcfg`
- L15 `test_rag_pipeline_structure_pins.py::test_every_rcfg_read_names_a_config_field`
- L16 `test_rag_pipeline_structure_pins.py::test_pipeline_entry_patches_are_allow_listed`
- L17 `test_scope_predicate_ratchet.py::test_no_new_conditional_tenant_predicates`
- L18 `test_service_singleton_ratchet.py::test_singleton_counts_do_not_grow[getters]`
- L19 `test_test_mode_branch_ratchet.py::test_test_mode_branches_do_not_grow`
- L20 `test_test_seam_env_reads_guarded.py::test_every_test_env_read_is_guarded_or_allowlisted`
- L21 `test_unmoderated_llm_calls_guard.py::test_unmoderated_llm_calls_do_not_grow`
- Release-only: `test_function_size_ratchet.py::test_raised_function_ceilings_carry_a_new_reason`, under `BACKLOG_TASK_FORMAT_BASE=origin/main`.

### Baseline rows by PR (ruling 9)

Unless a row says otherwise, "measured" means: lower it only if the fix leaves it below its ceiling.

| Baseline file | PR → rows |
|---|---|
| `tests/lint/endpoint_monkeypatch_baseline.json` | **RL** `api/v1/endpoints/rag_unified.py` (94 → 82). **R6b** `agent_client_protocol.py`. **R8b** `workspaces.py`. **R9a** `media/document_references.py`, `media/ingest_jobs.py`, `media/listing.py`, `media/navigation.py`. **R9b** `embeddings_v5_production_enhanced.py`, `evaluations/evaluations_embeddings_abtest.py`, `evaluations/evaluations_unified.py`, `feedback.py`, `prompt_studio/prompt_studio_evaluations.py`, `prompt_studio/prompt_studio_optimization.py`, `setup.py`, `vector_stores_openai.py`, `media_embeddings.py`. **R9c** `admin/admin_rbac.py`, `characters_endpoint.py`, `connectors.py`, `flashcards.py`, `monitoring.py`, `notes.py`, `notifications.py`, `paper_search.py`, `persona.py`, `prompts.py`, `research.py`, `storage.py`, `voice_assistant.py`, `watchlists.py`, and delete `audio/audio_presets.py`. **R11** `vn_assets.py`. New modules that drain to 0 get no row |
| `tests/lint/endpoint_getter_calls_baseline.json` | **R6b** `api/v1/endpoints/agent_client_protocol.py`. **R11** delete `media/document_references.py` (3); `api/v1/utils/cache.py` 3 → 5 and `media/navigation.py` 1 → 2 (net 0, ruling 5); `flashcards.py`, `llamacpp.py`, `vn_assets.py` measured |
| `tests/lint/charactersragdb_surface_baseline.json` | **R2a** `methods`, `private_member_reaches`. **R2b** `delegated_methods` (298 → 293) |
| `tests/lint/charactersragdb_delegated_callers_baseline.json` | **R2b** any row that fell. **R3a** `api/v1/endpoints/character_messages.py`, `core/Chatbooks/chatbook_service.py`. **R3b** `core/MCP_unified/tests/test_persona_visuals_module.py`, `core/Notes/organization_capture.py`, `core/Persona/memory_integration.py`, `core/Persona/visual_service.py` |
| `tests/lint/layering_baseline.txt` | **R5** delete `core.DB_Management -> core.VN_Assets: 1` (it falls to 0 once `derive_slot_status` moves) [rr B-1]. **R7a** `core.MCP_unified -> services` 11 → measured (expect 8), and delete `core.CodeGraph -> services: 1`. R4, R6a, R7b and R7c edit nothing |
| `tests/lint/db_management_logic_imports.txt`, core_to_api baseline | none |
| `tests/lint/function_size_baseline.json` | **R10a** 15 rows: the stale row, the 10 headroom rows, and the trimmed rows `create_transcription`, `import_notes`, `create_output`, `ensure_schema`. **R10b** `_create_schema_tables`, `_execute_rag_pipeline_run`, `agentic_rag_pipeline`. Any PR: a row G2 reports headroom on because of its own shrink |
| `tests/lint/env_read_baseline.json` | **R8a** `core/Jobs/manager.py` 124 → 119 [rv M1]; `core/Sandbox/service.py` 25 → 27 (ruling 7); measured: `api/v1/endpoints/persona.py`, `api/v1/endpoints/research_runs.py`, `core/DB_Management/Workflows_DB.py`, `core/Sandbox/runtime_capabilities.py`, `services/ingestion_sources_worker.py`. **R8b** none, unless the ruled fallback row is needed |
| `tests/lint/env_vars_undocumented_baseline.txt` | **R8a** delete lines 1638, 1639 and 1679 |
| `tests/lint/test_mode_branch_baseline.json` | **R11** delete line 112 (`lima_enforcer`); line 41 `watchlists.py` 5 → 3; add `core/Watchlists/source_preview.py` 2 (net 0, ruling 5) |
| `Helper_Scripts/ci/scope_predicate_baseline.txt` | **R1** delete lines 33-34 |
| `KEYWORD_NORMALIZATION_BASELINE` (test file) | **R1** |
| `test_test_seam_env_reads_guarded.py` ALLOWLIST | **R11** `GREATEST` |
| `test_env_vars_docs_ratchet.py` ALLOWLIST | **R8a** `DOCKER_HOST`, `DOCKER_CONTEXT` |
| RAG pins (`test_rag_pipeline_structure_pins.py`, `test_rag_pipeline_types.py`) | **RL** |
| `Docs/Operations/Env_Vars.md` + `Docs/Published/Env_Vars.md` | **R8a**, **R8b**, **R11** [rv M7]. Queue them |

Shared non-baseline files. These are not rows: whichever PR lands second rebases, and only the first two pairs are ordered [rr m-4].
- R9c and R11 both edit `VN_Assets/test_portability_api.py`; R11 goes first.
- R8a and R9c both edit the `persona.py:3576-3580` function; R8a goes first.
- R1 and R10b both edit `core/MCP_unified/tests/test_watchlists_module.py`, in different functions [dr m16].
- `api/v1/endpoints/vn_assets.py`: R5 (import lines 72/83, after the constants move), R7a (the preflight provider) and R11 (the storage lookups and line 1811).
- `api/v1/endpoints/media/listing.py`: R7b (`resolve_collection_media_ids` moves out) and R9a (module-attribute lookups for the drained patches).
- `api/v1/endpoints/evaluations/evaluations_embeddings_abtest.py`: R5 (schema import path) and R9b (the drain).
- `api/v1/endpoints/flashcards.py`: R5 (lines 139-140, cloze and export imports) and R11 (line 848).
- `RAG_NEW/integration/test_rag_agentic_api.py` and `test_rag_stream_parity.py`: RL (the `MultiDatabaseRetriever` patches) and R7c (the own-key patch repoints).

---

### Task RL: rag-pipeline lane green, RAG pins

**Files:**
- `app/api/v1/endpoints/rag_unified.py`: delete `_sync_retriever_overrides_to_pipeline` (695-714), its call (1631) and the `"sync_retriever_overrides"` entry (2398). Remove `MultiDatabaseRetriever` and `RetrievalConfig` from the import at lines 90-91, since neither has another use [dr m1].
- `app/core/RAG/rag_service/streaming_executor.py`: remove `"sync_retriever_overrides"` from `_EXTRA_CONTROL_KEYS` (90), and the hook (788-793).
- `app/core/RAG/rag_service/pipeline/retrieval.py:715`: `limit=state.top_k, alpha=state.hybrid_alpha`.
- `app/core/Claims_Extraction/extractor_registry.py:186` (`run_async_claims_strategy`).
- Tests repointed (13 sites):
  - `RAG_NEW/integration/test_rag_strict_extractive_nli_api.py:31`;
  - `test_rag_stream_parity.py` 125/201/394/789/846/916;
  - `test_rag_agentic_api.py` 126/216;
  - `test_rag_doc_researcher_api.py` 84/237/306;
  - `test_rag_source_health_endpoint.py:84`.
- New tests:
  - `RAG_NEW/unit/test_retrieval.py`: `test_evaluation_corpus_retrieval_uses_the_effective_top_k_and_alpha` [rv M5] [dr I3];
  - `tests/Claims/test_claims_extractor_catalog.py`: `test_only_auto_and_detect_resolve_off_the_loop` [dr m4].
- Pins:
  - `tests/lint/test_rag_pipeline_structure_pins.py`: line 527 `246` → `248`. Add, in sorted position in `PIPELINE_ENTRY_PATCH_ALLOWLIST`, `("tldw_Server_API/tests/RAG_NEW/integration/test_rag_batch_checkpoint_api.py", "test_batch_billing_decision_precedes_query_execution"): "batch",`. Ruling 13: the test patches `unified_pipeline.unified_rag_pipeline`, the kwargs shim the `/rag/batch` path still calls (R17). It records which queries reach the shim, to prove billing is decided before any query runs (#4330). This is the same seam as its four allow-listed batch neighbours [rv M6].
  - `tests/RAG_NEW/unit/test_rag_pipeline_types.py` (Step 3).
- Baseline: monkeypatch `rag_unified.py` 94 → 82.

- [ ] **Step 1: Red** (with the Postgres env [dr m3]).
  - `$PT tldw_Server_API/tests/RAG_NEW/integration/test_rag_strict_extractive_nli_api.py tldw_Server_API/tests/RAG/test_knowledge_qa_live_regressions.py tldw_Server_API/tests/RAG/test_restricted_postgres_media_retrieval.py` (serial, in this order): 8 failures with the `m1` document.
  - `$PT tldw_Server_API/tests/RAG_NEW/unit/test_rag_pipeline_types.py`: 3 failures.
  - L14-L16: 3 failures.
  - `$PT --timeout=60 -p no:xdist tldw_Server_API/tests/RAG_NEW/unit/test_post_verifier.py -k runtime_bound_real_claims_engine_starts_direct`: 5 `started_before_default_release` failures plus the 2 hang parameters timing out.
- [ ] **Step 2: Leak fix.** Delete the shim and hook. In each listed test, replace `monkeypatch.setattr(<rag_unified alias>, "MultiDatabaseRetriever", X)` with the same call on the `unified_pipeline` module. Where the test already patches `unified_pipeline` with the same `X` (216/217, 84/85, 237/238, 306/307), delete the rag_unified line.
- [ ] **Step 3: Pins.**
  - In `test_rag_pipeline_types.py`, add `ENTRY_ONLY = frozenset({"evaluation_fixed_base", "evaluation_corpus_index"})`, commented "runtime fields only `run_rag_pipeline` callers set (#4103)".
  - Test 1 becomes `set(FIELD_GROUP) == set(PARAMS) | HIDDEN | ENTRY_ONLY` and `len(FIELD_GROUP) == 248 == len(FIELDS)`.
  - The call-locals test asserts `len(out) == 248`.
  - `CONFIG_ONLY |= ENTRY_ONLY` and its assert becomes `54`.
  - Then the structure-pin edits above.
- [ ] **Step 4: Retrieval pin test first** [rv M5] [dr I3]. The test builds `rcfg = RagRunConfig.from_kwargs(query="q", top_k=10, hybrid_alpha=0.7, evaluation_corpus_index=recorder)` and a `PipelineState` with `top_k=3`, `hybrid_alpha=0.2`, following the construction used in `test_retrieval.py`. It calls `await run_retrieval(rcfg, state)` and asserts `recorder.calls == [{"limit": 3, "alpha": 0.2, …}]`.
  - It fails against `rcfg.retrieval.*`. Then change retrieval.py:715 and it passes.
  - The PR body notes that tuning requests (`rag_retrieval_tuning_execution.py:111-123`) set `top_k`/`hybrid_alpha` explicitly and no `search_depth_mode`, so depth presets cannot change them. Intent routing is the only remaining path that can, and only when enabled.
- [ ] **Step 5: Claims mode resolution.**
  - Add `test_only_auto_and_detect_resolve_off_the_loop`: patch `extractor_registry.resolve_claims_strategy_mode` with a wrapper that records `threading.get_ident()` and calls the original. With `requested_mode="auto"` the ident differs from the loop thread's; with `"llm"` it equals it. The `"llm"` half fails first.
  - Then in `run_async_claims_strategy`, use `asyncio.to_thread` only when `(requested_mode or "heuristic").strip().lower() in {"auto", "detect"}`; otherwise call inline.
- [ ] **Step 6: Green, and the TASK-16154 decision.**
  - Re-run Step 1.
  - If the 2 hang parameters pass in under 10 s, close TASK-16154 in this PR's backlog commit. AC #2 is met by the lane's `--timeout=180`.
  - Otherwise, say so in the PR body and leave TASK-16154 open as a release blocker.
- [ ] **Step 7: Lane run** [dr m2]. Set `RUNNER_TEMP=$TMPDIR/r-rl-runner` and the Postgres env. Run the lane's pytest command (`backend-required.yml` lines 349-419) verbatim, then its junit check script (420-512). Paste the result. The only allowed failures are the 2 hang ids, if step 6 kept them. Include the flashrank test if Step 0 handed it to RL.
- [ ] **Step 8: Monkeypatch row** (ruling 10). Read the measured value with `--tighten` and `git diff -U0`, run `git checkout -- tldw_Server_API/tests/lint/endpoint_monkeypatch_baseline.json`, then set `rag_unified.py` to 82 by hand. Paste `--summary`.
- [ ] **Step 9: Gates.**
  - G4: `RAG_NEW/unit/test_streaming_executor.py`, `RAG_NEW/unit/test_retrieval.py`, the 5 repointed integration files, `RAG_NEW/unit/test_stream_claims_tail.py`, `Claims/` (directory, `-n 2`), `Evaluations/test_recipe_rag_retrieval_tuning.py`.
  - G5: `_sync_retriever_overrides_to_pipeline`, `sync_retriever_overrides`.
  - Then G1-G3, then the PR.

### Task R1: unmoderated, scope predicate, keyword identity

**Files:**
- `app/core/Claims_Extraction/provider_adapter.py:41,52`: drop the `"llm_surface"` key; `perform_chat_api_call(**call, llm_surface=surface)`.
- `app/core/DB_Management/rag_security_audit.py:64`: `if user_id is not None:`.
- `app/core/Character_Chat/dictionary_metadata.py:58`: `tags.setdefault(normalize_keyword_identity(tag), tag)`.
- `app/core/Watchlists/starter_lists.py:396-411` (`_pack_matches_query`) [rv M4]. Ruling 14 requires casefolding both sides. Compute `query_identity = normalize_keyword_identity(query_lower)` once. The two tag comparisons become `query_identity in normalize_keyword_identity(tag)`. Name, description and region comparisons are not keyword identity, so they stay as they are.
- `app/core/Third_Party/Vixra.py:248-250`: rename the loop variable `tag` → `meta`.
- `app/core/MCP_unified/tests/test_watchlists_module.py:370-377`: rename `dup_exc` → `exc`.
- Baselines:
  - `Helper_Scripts/ci/scope_predicate_baseline.txt`: delete lines 33-34.
  - `KEYWORD_NORMALIZATION_BASELINE`: delete the entries at lines 77, 80 and 93; line 83 goes 4 → 2.
- New tests:
  - `RAG_NEW/unit/test_security_audit_store.py`: `test_audit_read_with_blank_user_id_returns_only_that_users_rows` [rv M9]. Write rows for two users; `read(None, …)` returns both, and `read("", …)` returns `[]`.
  - `Watchlists/test_starter_lists_catalog.py`: `test_tag_search_casefolds_both_sides`. A pack tagged `"Straße"` matches the query `"STRASSE"`.

- [ ] **Step 1: Red.** L11, L12, L17 and L21 fail. Both new tests fail.
- [ ] **Step 2: Make the edits.** All 4 ids and both tests pass.
- [ ] **Step 3: Gates.** G4: `RAG_NEW/unit/test_stream_claims_tail.py`, `RAG_NEW/unit/test_security_audit_store.py`, `RAG_NEW/unit/test_security_filters_sanitizers.py`, `Watchlists/test_starter_lists_api.py`, `Watchlists/test_starter_lists_catalog.py`, `Research/test_vixra_lookup_and_ingest.py`, `Research/test_vixra_sanitizers.py`, `app/core/MCP_unified/tests/test_watchlists_module.py`, and the `git grep -l chat_dictionar -- tldw_Server_API/tests` files (41; `-n 2`). Then G1-G3, then the PR.

### Task R2a: ChaCha methods to stores, private reaches via ctx, writing probe

**Files** [rv I1] [dr m5]:
- `app/core/DB_Management/ChaChaNotes_DB.py`. Move out:
  - `lock_note_clipper_state` (2949) → `chacha/note_store.py` `NoteStore`;
  - `create_quiz_with_questions` (8580) and `_insert_question_row` (8639) → new `chacha/quiz_store.py` `QuizStore(db)`. The latter is renamed public `insert_question_row`, because `CharactersRAGDB.create_question` (8601, which stays) calls it at 8625 and becomes `self.quiz_store.insert_question_row(...)`;
  - `append_study_assistant_turn` (9920) → new `chacha/study_assistant_store.py` `StudyAssistantStore(db)`;
  - `get_writing_sessions_by_ids` (10448) → new `chacha/writing_store.py` `WritingStore(db)`.

  No chacha store owns the quiz, study-assistant or writing tables today; only the schema modules mention them. Wire `self.quiz_store`, `self.study_assistant_store` and `self.writing_store` beside lines 1645-1668.
- Moved bodies:
  - keep their signatures and `conn` parameters;
  - reach the db's helpers (`_recount_quiz_questions`, `_normalize_quiz_correct_answer`, `_ensure_json_string`) through `self._db` in the three new db-built stores. `NoteStore` holds `_ctx`, not `_db` (note_store.py:136) [rr m-5]. So the moved `lock_note_clipper_state` calls `self._ctx.db._fetch_note_clipper_document_row(...)`, looked up at call time, because `Notes_NEW/integration/test_web_clipper_enrichment_transactions.py:234` patches that method on the db instance. These are counted reaches: the dry-run measured 282 in total, still under 294;
  - use `ctx.deserialize_row_fields` instead of `_deserialize_row_fields`.
- `chacha/native_chat_asset_store.py` and `chacha/native_fork_store.py`: every `self._db._get_current_utc_timestamp_iso()` → `self._db.ctx.utc_now_iso()`, and `self._db._generate_uuid()` → `self._db.ctx.new_uuid()`.
- Callers of the moved methods: the 5 app callers from the dry-run grep, plus `create_question`. `api/v1/endpoints/writing.py:1546` (`export_writing_snapshot`) [rv I2] replaces `if hasattr(db, "get_writing_sessions_by_ids")` with a probe of the store: `store = getattr(db, "writing_store", None)`, and if the store has the method, call `store.get_writing_sessions_by_ids(...)`. The per-row fallback stays for fakes.
- New test: `Writing/test_writing_endpoint_integration.py` `test_writing_snapshot_export_reads_sessions_in_one_batch`. Spy on `db.writing_store.get_writing_sessions_by_ids`, export a snapshot with 2 sessions, and assert exactly 1 call.
- Baseline `charactersragdb_surface_baseline.json`: `methods` → measured (expect 294, so no edit); `private_member_reaches` 294 → measured (expect 282).

**Interfaces:** Produces `db.note_store.lock_note_clipper_state(clip_id, *, conn)`, `db.quiz_store.create_quiz_with_questions(...)`, `db.quiz_store.insert_question_row(conn, ...)`, `db.study_assistant_store.append_study_assistant_turn(...)` and `db.writing_store.get_writing_sessions_by_ids(session_ids)`. Signatures are otherwise unchanged.

- [ ] **Step 1: Red.** L2 fails on 3 counts. The writing spy test fails, because the attribute moves.
- [ ] **Step 2: Move, repoint and probe.** Only L2's `delegated_methods` remains, and the spy test passes.
- [ ] **Step 3: Rows (ruling 10), then gates.**
  - G4: `ChaChaNotesDB/test_quizzes_basic.py`, `test_quiz_emq_group_persistence.py`, `test_quiz_assertion_reasoning_subtype.py`, `Quizzes/` (directory), `Flashcards/test_study_assistant_db.py`, `test_study_assistant_service.py`, `test_study_assistant_adapter_contract.py`, `Writing/test_writing_endpoint_integration.py`, `tests/test_b3_stage6.py`, `DB_Management/test_native_fork_commit.py`, `test_native_fork_transactions.py`, `test_native_retention_candidates.py`, `test_native_retention_lease.py`, `test_native_retention_receipts.py`, `Storage/test_native_chat_quota_reservations.py`, `Notes_NEW/integration/test_web_clipper_api.py`, `test_web_clipper_enrichment_transactions.py`.
  - G5: the 5 names plus `_insert_question_row`.
  - Then G1-G3, then the PR.

### Task R2b: delete the 10 new ChaCha delegations

**Files:**
- The bindings at `ChaChaNotes_DB.py` 12115-12467, for:
  - `get_conversation_settings_for_ids`, `count_conversations_grouped` (conversation_store);
  - `get_recent_tagging_messages`, `get_recent_memory_messages` (message_store);
  - `get_notes_by_ids`, `lock_note_studio_document` (note_store);
  - `list_conversation_keyword_links_for_ids`, `count_conversation_keyword_links_for_ids` (keyword_store);
  - `accept_persona_visual_candidate`, `add_persona_memory_entries` (persona_state_store).
- Delete the TYPE_CHECKING stub for `get_recent_tagging_messages` (1124) [dr m6].
- Every app and test caller changes `db.<name>` → `db.<store>.<name>`. This includes `core/Notes/studio_service.py:403` (`lock_note_studio_document`).
- `api/v1/endpoints/character_chat_sessions.py:8244` [rv I2]: probe `getattr(db, "conversation_store", None)` for `get_conversation_settings_for_ids` instead of the db. The per-conversation fallback stays for fakes.
- New test: `tests/test_character_sessions_batching.py` `test_session_list_reads_settings_in_one_batch`. Spy on `db.conversation_store.get_conversation_settings_for_ids` and assert 1 call for a 2-conversation list with `include_settings=True`.
- Baselines: surface `delegated_methods` 298 → 293; delegated-callers rows that fell → measured.

- [ ] **Step 1: Red.** L2 shows `delegated_methods 303 > 298`; the spy test fails after deletion, before the probe fix.
- [ ] **Step 2: Delete, repoint and probe.** L2 passes and the spy test passes.
- [ ] **Step 3: Rows, then gates.**
  - G4: `git grep -l -w <name> -- tldw_Server_API` hits for the 10 names, plus `Notes_NEW/unit/test_notes_studio_service.py`, `Notes_NEW/integration/test_notes_studio_api.py` [dr m6], and `tests/test_character_sessions_batching.py`.
  - Then G1-G3, then the PR.

### Task R3a / R3b: ChaCha delegated callers

The fix is `db.<method>` → `db.<store>.<method>`. Capability probes probe the store object. Rows: see "Baseline rows by PR".
- **R3a:**
  - `api/v1/endpoints/character_messages.py` (33>31);
  - `api/v1/endpoints/chat_workflows.py` (5, new);
  - `api/v1/endpoints/citations_verify.py` (4, new);
  - `core/Chatbooks/chatbook_service.py` (53>37, including 5 `hasattr`/`getattr` probes);
  - `core/Sync/v2/chat_h4_continuity.py` (14, new).

  Tests: `Chat_Workflows/`, `RAG/test_citations_verify_api.py`, `Chatbooks/` (`-n 2`), `Sync/test_sync_v2_chat_h4.py`, and the `git grep -l -w character_messages -- tldw_Server_API/tests` hits.
- **R3b:**
  - `core/Agent_Orchestration/agent_lessons_service.py` (5, new);
  - `core/Character_Chat/modules/character_memory_extraction.py` (1, new);
  - `core/MCP_unified/tests/test_persona_visuals_module.py` (23>18);
  - `core/Notes/organization_capture.py` (12>5);
  - `core/Persona/memory_integration.py` (10>9);
  - `core/Persona/visual_conversion_worker.py` (5, new);
  - `core/Persona/visual_service.py` (36>34);
  - `core/Sync/v2/materializers/notes_organization.py` (3, new).

  Tests: `Agent_Orchestration/test_agent_lessons_and_skill_promotion_horizon3.py`, `Character_Chat_NEW/unit/test_character_memory.py`, `Character_Chat_NEW/integration/test_character_memory_endpoint.py`, `Persona/` (`-n 2`), `Notes/test_notes_organization_sync_api.py`, `Notes/test_notes_organization_sync_surfaces.py`, `ChaChaNotesDB/test_note_folders.py`, and the in-app module test.

- [ ] **Step 1: Red.** L1 lists this PR's modules.
- [ ] **Step 2: Repoint.** Those modules are gone from L1. After R3b, L1 passes.
- [ ] **Step 3: Rows, then G1-G4, then the PR.**

### Task R4: DB import cycles

**Files:**
- Create `app/core/Security/evaluation_ledger_guard_sql.py` with the 4 constants, moved verbatim. Delete `app/core/DB_Management/evaluation_ledger_schema.py`. Repoint `core/AuthNZ/profile_user_write_guard.py:21`, `core/DB_Management/Resource_Daily_Ledger.py:11` and `tests/AuthNZ/unit/test_profile_user_write_guard.py:1426`.
- `app/core/Watchlists/template_store.py`: drop the module-level `FileLock, LockAcquisitionError` import (27). Import both inside `_template_lock` (261) and `_read_state` (580); import `FileLock` for annotations under `TYPE_CHECKING`.

  PR-body note [rv M13]: this is a real import-time cut. template_store no longer loads `core.Infrastructure` (and so `Circuit_Breaker_Registry_DB`) at import. The dbm ratchet deliberately does not follow function-level imports (its documented known limit), so the cut is what makes L4 pass. It is not a counter escape.
- `git mv app/core/claims_pagination.py app/core/Utils/claims_pagination.py`. Repoint `Claims_Extraction/claims_service.py:40`, the three `media_db/runtime/claims_*_ops.py` and `tests/Claims/test_claims_pagination_ceiling.py:15`.
- `git mv app/core/reminder_schedule.py app/core/Utils/reminder_schedule.py`. Repoint `endpoints/reminders.py:15`, `endpoints/scheduled_tasks_control_plane.py:47`, `schemas/reminders_schemas.py:14`, `DB_Management/Collections_DB.py:69` and `services/reminders_scheduler.py:33`.
- Baselines: none.

- [ ] **Step 1: Red.** L4 shows 11 problems; L13 shows the `claims_pagination` and `reminder_schedule` lines.
- [ ] **Step 2: Move and repoint**, with no shims. L4 passes; both L13 lines are gone; `core.DB_Management -> core.Watchlists: 2` is unchanged. Then the import smoke for `profile_user_write_guard`, `Resource_Daily_Ledger`, `template_store` and `Collections_DB`.
- [ ] **Step 3: Gates.** G4: `AuthNZ/unit/test_profile_user_write_guard.py`, `AuthNZ/integration/test_resource_daily_ledger_postgres.py`, `Audio/test_audio_quota_rg_and_ledger.py`, `Watchlists/test_watchlists_template_store.py`, `Collections/test_collections_schema_bootstrap.py`, `Collections/test_collections_postgres_bootstrap.py`, `Claims/test_claims_pagination_ceiling.py`, `Notifications/test_reminders_api.py`, `Notifications/test_reminder_jobs_worker.py`. Then G1-G3 and G5, then the PR.

### Task R5: persistence→domain statements, by module moves (ruling 8) [rv I6] [dr B1]

**Decision (ruling 8).** Plain dicts are not enough for the Evaluations statements. `EvaluationsDatabase` uses `EmbeddingsABTestConfig` behaviour inside its own transactions:
- `with_default_chunking()` (1423, 1433, 1497);
- model equality as the idempotency and run-config conflict check (1446, 1497);
- `.arms`/`.queries` to write child rows (1459-1475);
- `model_dump_json()` (1455).

Moving that into dict callbacks would move transaction-scoped logic (Review Focus 4). So the pydantic-only modules move whole.

Rules:
- `git mv` each module into `core/DB_Management/`.
- Repoint every importer (G5 across `tldw_Server_API`). No shim stays at the old path, and the domain package keeps no copy of the names.
- Changing an import line in `api/v1/schemas/*.py` is an import change, not a model change. Its existing "re-exported for the API layer" names stay re-exported from api/v1/schemas, as today.
- Moves:
  - `core/Evaluations/embeddings_abtest_schemas.py` → `core/DB_Management/embeddings_abtest_schemas.py` (pydantic-only; 8 app + 3 test importers). This carries `ABTestDefinitionConflict` with it;
  - `core/Evaluations/synthetic_eval_schemas.py` → `core/DB_Management/synthetic_eval_schemas.py` (pydantic and enum only; 4 app importers);
  - `core/Evaluations/recipe_evidence.py` → `core/DB_Management/evaluation_recipe_evidence.py` (stdlib only);
  - `core/Flashcards/cloze.py` → `core/DB_Management/chacha/flashcard_cloze.py` (whole module, so `InvalidClozeFront`, which `flashcards.py` catches 4×, moves with `validate_cloze_front`) [dr m7];
  - `core/Flashcards/export_formats.py` → `core/DB_Management/chacha/flashcard_export_formats.py`;
  - `core/Persona/state_documents.py` → `core/DB_Management/chacha/persona_state_documents.py`;
  - `core/Prompt_Management/prompt_export_files.py` → `core/DB_Management/prompt_export_files.py`;
  - `core/VN_Platform/generation_profiles.py` → `core/DB_Management/vn_generation_profiles.py`;
  - `core/VN_Assets/constants.py` → `core/DB_Management/vn_asset_constants.py` (12 app + 2 test importers);
  - `VN_Assets/models.VNAssetApprovalFile` only. It is a type alias (models.py:14), not a class [rr B-1]. `models.py` imports `constants` and has 8 app importers, so move just that alias and the constants it uses into `core/DB_Management/vn_asset_contracts.py`, and repoint its importers.
  - **`VN_Assets/state.derive_slot_status`** [rr B-1]. After the constants move, `core/VN_Assets/state.py:7` and `models.py:8` import `core.DB_Management.vn_asset_constants` at module level, and `VN_Assets/__init__.py` imports both. That makes `state` DB-loading, so the baselined import at `VNAssetPacks_DB.py:25` would become a 12th dbm offender (`VNAssetPacks_DB -> core.VN_Assets.state`). Fix, as simulated by the re-review:
    - move the pure `derive_slot_status` (state.py:25-60, which uses constants only) to `core/DB_Management/vn_asset_slot_state.py`, importing `vn_asset_constants`;
    - repoint `core/DB_Management/VNAssetPacks_DB.py:25`, `core/VN_Assets/service.py:62` (which keeps `derive_pack_readiness` from `state`) and `tests/VN_Assets/test_state_machine.py:2-4`;
    - drop the name from `core/VN_Assets/__init__.py` (the import at 18-20 and `__all__` at 34). Nothing imports it through the package, and `derive_pack_readiness` does not use it.
- Stop rule: a move that needs anything not listed here → stop and report.
- Rows [rr B-1]: VNAssetPacks_DB's last `core.VN_Assets` import goes, so `core.DB_Management -> core.VN_Assets` measures 0: **delete that line** from `layering_baseline.txt`, because it fell. `db_management_logic_imports.txt` is unchanged; L4 stays at dev's 11 offenders, all R4's. All other rows end at their baseline.

- [ ] **Step 1: Red.** L13 lists the 6 DB_Management pairs.
- [ ] **Step 2: Move and repoint.** The 6 lines are gone, `core.DB_Management -> core.VN_Assets` is deleted, and L4's offender list is identical to the base run's (no `VN_Assets.state` line) [rr B-1]. Then the import smoke for each moved module and each repointed importer, including `core.VN_Assets` (the package).
- [ ] **Step 3: Gates.**
  - G4: every hit file of G5's `git grep -w` for the moved module paths and names, run (`-n 2`), plus `Evaluations/` (directory, `-n 2`), `Flashcards/`, `Persona/`, `Prompt_Management_NEW/`, `VN_Assets/`.
  - Then G1-G3, then the PR.

### Task R6a: ACP event-bus registry into core

**Files** [rv M14] [dr m8]:
- Move `_SESSION_EVENT_BUSES`, `_SESSION_EVENT_BUSES_LOCK`, `get_session_event_bus` and `get_or_create_session_event_bus` from `api/v1/endpoints/agent_client_protocol.py:108-140` to the end of `core/Agent_Client_Protocol/event_bus.py`.
- Delete `register_session_event_bus`: `git grep -w` finds no caller anywhere.
- The endpoint imports only the two functions it uses, and drops `SessionEventBus` from its imports if ruff reports it unused.
- Repoint `endpoints/acp_multiplex.py:27`, `core/Agent_Client_Protocol/runner_client.py:211` (keep it function-local; change only the module path) and `tests/Agent_Orchestration/test_fleet_supervisor_horizon3.py:9`.
- Baselines: none.

- [ ] **Step 1: Red.** L3 fails; L13 lists `core.Agent_Client_Protocol -> api.v1.endpoints.agent_client_protocol`.
- [ ] **Step 2: Move.** L3 passes and the L13 line is gone. Then the import smoke.
- [ ] **Step 3: Gates.** G4: `Agent_Client_Protocol/` (`-n 2`), `Agent_Orchestration/test_fleet_supervisor_horizon3.py`, `AuthNZ/test_websocket_route_auth_matrix.py`. Then G1-G3 and G5, then the PR.

### Task R6b: ACP getters → `Depends`, runner by a lazy provider [rv I3]

**Files:**
- `core/Agent_Client_Protocol/runner_client.py`: add `def acp_runner_factory() -> Callable[[], Awaitable[ACPRunnerClient]]: return get_runner_client`. It returns the module global at call time, so a patch of `runner_client.get_runner_client` reaches it. Resolving the dependency starts nothing; the route awaits the factory exactly where it called `get_runner_client()` before.
- `api/v1/endpoints/agent_client_protocol.py` [rv M2]: the diff since 1ad009d256 adds 22 getter lines (13 hub, 9 runner); the count must come down to 49 or fewer. **Convert route bodies only** [rr m-1]: that removes 31 call sites, more than the 21 needed.
  - Routes take `hub: ACPInteractiveControlHub = Depends(get_acp_interactive_control_hub)`. That getter is a side-effect-free singleton accessor (`interactive_controls.py:627`).
  - Routes take `runner_factory = Depends(acp_runner_factory)`.
  - Both parameters are declared **after** `user`.
  - Module-level helpers keep their direct calls, unchanged. `_get_available_agents()` is called with no arguments by `admin/admin_acp_agents.py:62-66`, and `acp_multiplex.py:26` imports `get_runner_client` from this endpoint, so both stay as they are.
- Tests: the 15 `tests/Agent_Client_Protocol/` files and `AuthNZ/test_websocket_route_auth_matrix.py` that patch either getter for a converted route switch to `app.dependency_overrides[get_acp_interactive_control_hub]` and `[acp_runner_factory]`. Drain `test_acp_transport_lifecycle.py`'s +3.
- New test [rr m-1]: `Agent_Client_Protocol/test_acp_endpoints.py` `test_runner_starts_only_for_an_authenticated_request`, one per converted route family (REST, SSE, WS).
  - Leave `acp_runner_factory` real, and patch `runner_client.get_runner_client` with an async recorder that returns a fake runner.
  - Unauthenticated: 401 (WS: close code 4401, agent_client_protocol.py:1038), and no record.
  - REST routes with a body, authenticated but with an invalid body: 422, and no record. This is the case that tells a lazy provider from an eager one declared after `user`.
  - Authenticated with a valid request, as the positive control: exactly 1 record.
- Baselines: getters and monkeypatch rows for `agent_client_protocol.py` → measured. No function_size row applies: the dry-run found none of this endpoint's handlers is over 300 lines.

- [ ] **Step 1: Red.** L18 lists `agent_client_protocol.py: calls 70 > ceiling 49`; L5 lists `73 > 70`.
- [ ] **Step 2: Write `test_runner_starts_only_for_an_authenticated_request`.** At the branch base it passes, because the body calls `get_runner_client()` only after `user` and body validation. It pins the invariant the conversion must keep. Then two throwaway mutations prove the test can fail:
  - a provider that awaits `get_runner_client()` (eager) fails the 422 case;
  - declaring the parameter before `user` fails the 401 case.
- [ ] **Step 3: Convert routes and tests.** Mutation check per converted file [rv M16]: remove the override and run under `$PT --timeout=60`. Record "fails", and treat "hangs" as a finding. Both lint messages are gone.
- [ ] **Step 4: Rows, `--summary`, then gates.** G4: `Agent_Client_Protocol/` (`-n 2`), `AuthNZ/test_websocket_route_auth_matrix.py`. Then G1-G3, then the PR.

### Task R7a: core→services edges

The stop rule applies.
- **Admin_Webhooks** [rv I4]. `core/Admin_Webhooks/incident_reconciler.py` stops importing `services.admin_system_ops_service`. Its entry points take `ops: ModuleType` (the module object) and read `ops._STORE_PATH`, `ops._STORE_LOCK`, `ops._store_file_lock`, `ops._load_store_strict`, `ops._atomic_write_store` and `ops._pending_incident_markers` **at call time**. That keeps late binding and the tests' patches on the service module.
  - The services caller (`admin_webhook_delivery_runtime.py`) passes `admin_system_ops_service`.
  - The 9 test constructions pass the module too.
  - The row ends at 2.
- **File_Artifacts.** `export_job_storage.py:21` and `file_artifacts_service.py` stop importing `storage_quota_service.get_storage_service`. They take `storage_service_provider: Callable[[], Awaitable[Any]]` from their callers. Callers pass `storage_quota_service.get_storage_service` as a module-attribute reference, so patches still reach it. New pair, which ends at 0.
- **MCP resolver** [rv M3] [dr I7] [rr m-3]. `git mv app/services/mcp_hub_workspace_root_resolver.py app/core/Sandbox/workspace_root_resolver.py` (controller ruling). It imports only `core.Sandbox.service`, and `core/Sandbox/__init__.py` imports only `runtime_capabilities`. So importers load roughly what they load today. `core/MCP_unified/__init__.py`, by contrast, eagerly loads server, registry and auth (151 modules), so it is not the destination. No `core/Sandbox/` module of that name exists. Repoint every importer and every string patch target:
  - `core/CodeGraph/workspace.py`;
  - the MCP `filesystem`, `git`, `lsp` and `run_command` modules;
  - `services/mcp_hub_{multi_root_path,path_enforcement,path_scope}_service.py` and `services/mcp_hub_service.py`;
  - in-app `core/MCP_unified/tests/test_filesystem_module.py` and `test_workspace_root_resolver.py`;
  - `tests/Agent_Orchestration/test_workspace_api_helpers.py`, `tests/MCP/test_mcp_tools_execute_authz.py` and `tests/MCP_unified/test_mcp_hub_workspace_root_resolver.py`.

  Rows: `core.MCP_unified -> services` 11 → measured (expect 8); delete `core.CodeGraph -> services: 1`.
- **VN preflight** [dr m9] [rr m-5]. The new statement is `core/VN_Assets/preflight.py:23` `from services import storage_quota_service`. Its function takes the storage provider from its caller, as File_Artifacts does. The caller in `api/v1/endpoints/vn_assets.py` passes a per-request lookup, `lambda: storage_quota_service.get_storage_service()`, and never a bound reference. That way `tests/VN_Assets/test_vn_assets_api.py:309/338/367`, which patch `storage_quota_service.get_storage_service`, keep their stubs. The `worker_startup_policy` import (on main already) stays, and the row ends at 2.

Tests (G4):
- `Admin_Webhooks/test_incident_marker_reconciler_sqlite.py`, `…_postgres.py`, `test_incident_producers.py`, `test_retention_health_runtime.py`;
- `Admin/test_admin_system_ops_service.py`, `Admin/test_admin_ops_new_endpoints.py`, `Admin/test_admin_ops_reports.py`, `Admin/test_admin_ops_dependencies.py` [rv I4];
- `Files/test_file_export_accounting.py`, `Files/test_export_cleanup_recovery.py`, `FileArtifacts/`, `AuthNZ/integration/test_generated_file_quota_denial.py`;
- the 5 resolver test files above, plus `tests/CodeGraph/` if it exists (`git grep -l -w CodeGraph -- tldw_Server_API/tests`);
- `MediaIngestion_NEW/unit/test_media_ingest_startup.py`, `VN_Assets/` (`-n 2`, including `test_vn_assets_api.py` [rr m-5]).

- [ ] **Step 1: Red.** L13 lists the 4 pairs.
- [ ] **Step 2: Fix.** The 4 lines are gone, and the two row edits are made by hand (ruling 10). Then the import smoke.
- [ ] **Step 3: Gates.** G1-G5, then the PR.

### Task R7b: services→schemas, LLM_Calls→Chat, endpoint→endpoint

The stop rule applies [rv I5].
- **Validator** [rv M11]. Move `positive_quick_ingest_media_id` (`api/v1/schemas/media_collections.py:153`, which has no internal use) to `core/Utils/media_ids.py`. Repoint its 3 users: `endpoints/media/collections.py:34`, `endpoints/media/quick_ingest_dispatch.py:25` and `services/media_ingest_jobs_worker.py:25`. No re-export from the schemas module. The row `services -> api.v1.schemas` ends at 33.
- **Stream closer** [rv I5] [dr m10]. The Chat closer depends on `invoke_stream_close_bounded`, `_invoke_sync_close_bounded`, `await_stream_operation_bounded`, `STREAM_CLEANUP_TIMEOUT_SECONDS` and `_STREAMING_NONCRITICAL_EXCEPTIONS`; these are used in 11 modules and patched in 3 tests. That is too large a cluster to move.
  - **Ruling 16** [rr NA-1]: keep today's guarantee that the caller's `aclose()` returns only after the close has finished or 50 ms have passed (streaming_utils.py:914-944). A fire-and-forget daemon does not give it.
  - In `core/LLM_Calls/gateway.py`, add `async def _close_unstarted_source_bounded(source: Any) -> None`, and call it in place of the Chat import and call at 1058/1064 (`except BaseException:` in `owned()`). It mirrors Chat's closer, using only LLM_Calls:
    - `close_fn = getattr(source, "close", None)`; return if it is not callable;
    - `deadline = time.monotonic() + _EAGER_STREAM_CLOSE_TIMEOUT_SECONDS`, a module constant `0.05`, the same value as Chat's `STREAM_CLEANUP_TIMEOUT_SECONDS`;
    - loop:
      - `remaining = deadline - time.monotonic()`. If `remaining <= 0`, log a warning ("Unstarted sync stream close skipped: daemon capacity remained exhausted") and return. Check this first: `await_bounded_daemon_with_timeout` raises `ValueError` on a non-positive timeout.
      - `await bounded_daemon.await_bounded_daemon_with_timeout(close_fn, pool=bounded_daemon.STREAM_CLEANUP_DAEMON_POOL, name="llm-gateway-eager-stream-admission-close", timeout_seconds=remaining, timeout_message="Unstarted sync stream close exceeded bounded timeout")`, then return. This is the same pool Chat's `_invoke_sync_close_bounded` uses (streaming_utils.py:623).
      - `except DaemonCapacityError`: `await asyncio.sleep(0)` and retry.
      - `except TimeoutError`: debug log, return.
      - Close errors: catch a local tuple with the same members as `streaming_utils._STREAMING_NONCRITICAL_EXCEPTIONS` (line 70), debug-log `stream_type` and `error_type` as Chat does today, and return.
  - Delete the alias `close_unstarted_sync_stream_bounded` (`streaming_utils.py:947`); the gateway was its only user (G5).
  - **Pin tests** [rr NA-1], added to `tests/LLM_Calls/test_usage_accounting.py`. Both must pass at the branch base, with Chat's closer, and after the change. A fire-and-forget close fails the first. Each calls `stream = await gateway._bridge_eager_sync_stream("openai", source)`, then `await stream.aclose()`:
    - `test_eager_stream_close_finishes_before_aclose_returns`: `source.close()` sleeps 20 ms, then sets a flag. The flag is set when `aclose()` returns.
    - `test_eager_stream_close_that_never_returns_is_bounded`: `source.close()` waits on a `threading.Event` the test sets only in `finally`. `aclose()` returns within 0.5 s.
- **Skills provider** [rv M11]. Move `get_skills_service` and the private helpers that travel with it (`_get_cached_skills_service`, `_SKILLS_SERVICE_ATTRIBUTE` at skills.py:76, and the `_skills_service` alias) from `endpoints/skills.py` to `api/v1/API_Deps/skills_deps.py`. Both endpoints import it from there; it stays the same function object, so `dependency_overrides` keys match. Repoint `Skills/integration/test_skills_api.py:232-238` (`skills_endpoint._get_cached_skills_service`).
- **Collection ids.** Move `resolve_collection_media_ids` (`endpoints/media/listing.py:361`) to `api/v1/utils/media_collections.py`. `listing.py` and `media_embeddings.py:425` import it from there.

Tests (G4): `MediaIngestion_NEW/integration/test_media_ingest_job_dispositions.py`, `DB_Management/test_media_ingest_worker_content_scope.py`, `Media/test_media_ingest_jobs_postgres_scope.py`, `Collections/test_quick_ingest_dispatch.py`, `LLM_Calls/test_usage_accounting.py`, `Chat/unit/test_chat_service_fallback.py`, `Chat/unit/test_async_stream_task_capacity.py`, `Chat/integration/test_chat_llm_tokens_quota_402.py`, `LLM_Adapters/integration/test_adapters_chat_endpoint_error_sse_google_mistral.py`, `Agent_Orchestration/test_agent_lessons_and_skill_promotion_horizon3.py`, `Skills/` [rv M11], `Media/test_media_ux_contracts_adr143.py`.

- [ ] **Step 1: Red.** L13 lists these 4 pairs. Add the two closer pin tests and run them at the branch base: both pass, which pins today's behaviour [rr NA-1].
- [ ] **Step 2: Fix.** The 4 lines are gone, and both pin tests still pass. Then the import smoke.
- [ ] **Step 3: Gates.** G1-G5, then the PR.

### Task R7c: BYOK own-key helpers into core (services→API_Deps) [rv I5]

**Files:**
- Move `users_own_key_serves` (`usage_quota_deps.py:71`) and `users_own_key_credentials` (108), with any private helpers only they use, into `core/Provider_Credentials/own_key.py`. `as_quota_user_id` and `USER_KEY_SOURCE` already live in `core.Usage`.
- Inside `own_key.py`, `users_own_key_credentials` calls `users_own_key_serves` as a module global, so a patch on `own_key.users_own_key_serves` reaches it.
- Every caller looks the helpers up through the module attribute (`own_key.users_own_key_serves(...)`) and never binds them by name:
  - `usage_quota_deps.py`'s remaining functions;
  - `endpoints/chat.py:347,366`;
  - `endpoints/llm_providers.py:1932`;
  - `API_Deps/media_processing_deps.py:678`;
  - `services/study_pack_jobs_worker.py:12,75`.
- Every test patch of `usage_quota_deps.users_own_key_*` repoints to `own_key`. The files are:
  - `Usage/test_llm_quota_decision.py` (11);
  - `Character_Chat_NEW/unit/test_chat_completion_precheck.py` (4);
  - `Chat/integration/test_chat_llm_tokens_quota_402.py` (4);
  - `test_chat_provider_override_store_boundary.py` (2), `test_document_generation_endpoints.py`, `test_messages_endpoint.py`;
  - `Chat/unit/test_messages_native_usage_recording.py` (2);
  - `Chat_NEW/integration/test_roleplay_resume_completion.py`;
  - `Chat_NEW/unit/test_llm_providers_own_key.py` (2);
  - `Evaluations/test_evaluations_stage1_route_and_error_regressions.py`;
  - `LLM_Adapters/unit/test_llm_provider_catalog_routes.py`;
  - `RAG_NEW/integration/test_rag_agentic_api.py`, `test_rag_stream_parity.py`;
  - `tests/helpers/llm_quota.py` (2, lines 59/95).
- Three tests import `users_own_key_credentials` from `usage_quota_deps` inside a function, and would raise ImportError. Repoint them to `own_key` [rr m-2]: `Evaluations/unit/test_eval_runner.py:547`, `Evaluations/unit/test_evaluation_manager.py:748` and `Services/test_outputs_service.py:294`.
- The row `services -> api.v1.API_Deps` ends at 18 (the worker's `DB_Deps` import is on main already).
- These are the TASK-15571 BYOK rules. Any test whose outcome changes means stop and report.

- [ ] **Step 1: Red.** L13 lists `services -> api.v1.API_Deps: 19 > 18`. Run the G4 files at base; they pass.
- [ ] **Step 2: Move, look up by module attribute, repoint patches.** L13's line is gone. One stub-removal check per repointed file. Then the import smoke.
- [ ] **Step 3: Gates.** G4: every file above, including the 3 import sites [rr m-2], plus `Usage/` (`-n 2`), `DB_Management/test_study_pack_worker_operation_lifecycle.py`, `test_study_pack_worker_owner_contract.py`. Then G1-G3 and G5, then the PR.

### Task R8a: env reads through typed sections (all but PTY), docs, Sandbox (c)

**Accessor convention (also R8b's interface):**
- Each key gets one function `<key_lower>_env() -> str | None` in a `config_sections` module: `resolve(("<KEY>",), blank_env=True).value`. It handles **one key**, reads live, keeps blank, and returns `None` when unset.
- Call sites keep their own default, parse, errors and `or` chains: `v = x_env(); v = d if v is None else v` equals `os.getenv(K, d)`.
- These are uncounted: call sites pass no literal key, and `core/config_sections/*` resolver reads are exempt (test_env_read_ratchet.py:84).

**Files:**
- `api/v1/endpoints/media/file.py:84,86` → `config_sections.auth.jwt_secret_key_env()` and `single_user_api_key_env()`. These lines are 84/86 at f6e5b560f1 [dr m11].
- `config_sections/jobs.py` + `jobs_lease_max_seconds_env()`. It replaces all 6 `JOBS_LEASE_MAX_SECONDS` reads in `core/Jobs/manager.py` (4541, 7102, 7276, 7347, 8758, 8814) [rv M1] and the one in `services/ingestion_sources_worker.py`, as `int(x_env() or "3600")`. Garbage values still raise.
- New `config_sections/persona.py` `persona_visual_portability_worker_enabled_env()` → `api/v1/endpoints/persona.py:3577`.
- `core/Streaming/streams.py` + `default_queue_maxsize() -> int` (holding its own read from 157) → `api/v1/endpoints/research_runs.py:186` as `max(1, default_queue_maxsize())`.
- `config_sections/audio.py` + `voice_assistant_max_audio_bytes_env()` → `api/v1/endpoints/voice_assistant.py:1265`.
- New `config_sections/workflows.py` `workflows_artifact_gc_enabled_env()` and `workflows_artifact_retention_days_env()` → `core/DB_Management/Workflows_DB.py:3558-3559`. The GC flag keeps `core.testing`'s parser on the raw value.
- New `config_sections/evaluations.py` `evaluations_persona_dialogue_max_work_env()` → `core/Evaluations/recipes/persona_dialogue_tree_robustness.py:29`.
- New `config_sections/reminders.py` `reminders_scheduler_tz_env()` → `core/Reminders/reminder_jobs.py:35`.
- `core/Sandbox/runners/firecracker_runner.py` + `firecracker_fake_exec_env() -> str | None` (the raw `os.getenv`), used at its line 288 and at `core/Sandbox/runtime_capabilities.py:839`. Each keeps its own truthiness function.
- `core/Sandbox/service.py`: ruling 7, an entry and no code change.
- Docs: Env_Vars.md documents `EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK` (default 4096), `NOTES_ATTACHMENT_MAX_BYTES` and `VOICE_ASSISTANT_MAX_AUDIO_BYTES`. Then refresh and include the Published diff.
- ALLOWLIST:
  - `"DOCKER_HOST": "Set by the Docker CLI's environment; the sandbox only hashes it into a host fingerprint (TASK-13950.231)"`;
  - `"DOCKER_CONTEXT"`: the same wording.
- Rows: see "Baseline rows by PR". The `service.py` reason is `"Docker's own client variables, hashed into a host fingerprint; not tldw settings (ruling 7, TASK-13950.231: the service drives the docker CLI and holds no client base_url)"`. Delete any further `env_vars_undocumented` stale line that a moved read creates.

- [ ] **Step 1: Red.** L6 lists 11 of its 13 modules. L7 fails. L8 lists this PR's 5 names and 3 stale rows.
- [ ] **Step 2: Accessor tests first.** Add one parametrized test per single-key accessor (unset → `None`; blank → `""`; `"7"` → `"7"`) to `tests/Config/test_config_sections_typed_loaders.py`. They fail with ImportError. The two-key PTY case belongs to R8b [dr m11].
- [ ] **Step 3: Accessors and call sites.** The tests pass, and the characterization test is unchanged and green. Then the import smoke [dr m11]: `core.DB_Management.Workflows_DB`, `core.Jobs.manager`, `services.ingestion_sources_worker`, `core.Evaluations.recipes.persona_dialogue_tree_robustness`, `core.Reminders.reminder_jobs`, `core.Sandbox.runtime_capabilities`, `core.Sandbox.runners.firecracker_runner`, and the endpoints `media.file`, `persona`, `voice_assistant`, `research_runs`.
- [ ] **Step 4: Docs, ALLOWLIST and rows** (ruling 10). L7 passes; L6 and L8 list only the PTY items.
- [ ] **Step 5: Gates.** G4: `Jobs/test_jobs_batch_renew_routing.py`, `Jobs/test_fairness_and_renew.py`, `Jobs/test_jobs_adaptive_lease_sqlite.py`, `Jobs/test_jobs_config_endpoint.py`, `Ingestion_Sources/` (`-n 2`), `Persona/test_persona_visuals_api.py`, `Services/test_persona_visual_jobs_worker_startup.py`, `Research/test_research_run_io.py`, `Chat/unit/test_chat_service_fallback.py`, `VoiceAssistant/test_ws_integration.py`, `Services/test_workflows_artifact_gc_service.py`, `Workflows/test_workflows_artifact_gc_service.py`, `Evaluations/test_persona_dialogue_tree_recipe.py`, `Notifications/test_reminder_jobs_worker.py`, `Notifications/test_reminders_api.py`, `sandbox/test_runtime_capabilities_policy.py`, `sandbox/test_cancel_confirmation.py`, `Media/test_document_workspace_adr146.py`, `Media/test_media_ux_contracts_adr143.py`. Then G1-G3, then the PR.

### Task R8b: PTY / workspaces

**Interfaces:** Consumes R8a's convention.

**Files:**
- New `config_sections/workspaces.py` with four single-key raw accessors [rv M10]: `workspace_pty_enabled_env()`, `tldw_workspace_pty_enabled_env()`, `workspace_pty_max_per_user_env()` and `workspace_pty_max_total_env()`.
- `api/v1/endpoints/workspaces.py:2899-2906` (`_is_workspace_pty_enabled`): keep the chain `str(workspace_pty_enabled_env() or tldw_workspace_pty_enabled_env() or "")`. This preserves first-non-empty, so `A=" "`, `B="1"` still yields `" "` → False.
- `core/Workspaces/pty_terminal_manager.py`:
  - `_read_positive_int_env(name, default)` becomes `_positive_int(raw: str | None, default: int) -> int`, with the same parse;
  - hoist the allowlist to module level as `_SAFE_ENV_KEYS = (...)` and `_CHILD_ENV_KEYS = _SAFE_ENV_KEYS + ("SHELL",)` [dr m12];
  - reshape (ruling 3, first try): `parent = {k: v for k, v in os.environ.items() if k in _CHILD_ENV_KEYS}`; `shell_bin = shell or parent.get("SHELL") or "/bin/sh"`; `env = {k: parent[k] for k in _SAFE_ENV_KEYS if k in parent}`.

  If review rejects the reshape, take the ruled fallback row `{"reads": 3, "import_time": 0, "reason": "builds the child shell's environment from a safe allowlist so server secrets never reach user terminals"}`.
- Workspaces drain [dr I4]. The +2 patches are `ws_endpoints._PTY_MANAGER` and `ws_endpoints.SubagentWorktreeService` (test lines 526-527).
  - The PTY routes (REST and the WS terminal route) take `pty: PTYSessionManager = Depends(get_pty_session_manager)`, the provider at workspaces.py:2942, and stop reading `_PTY_MANAGER` directly.
  - The endpoint looks up `subagent_worktree_service.SubagentWorktreeService` through its module (`core/Workspaces/subagent_worktree_service.py`).
  - The test uses `app.dependency_overrides[ws_endpoints.get_pty_session_manager] = lambda: isolated_pty_mgr` and patches `subagent_worktree_service.SubagentWorktreeService`.
  - The monkeypatch row `workspaces.py` stays at 1 (or goes to measured).
- Docs: Env_Vars.md documents the 4 PTY names. ALLOWLIST `SHELL` only if L8 still reports it (the dry-run shows it does not).

- [ ] **Step 1: Red.** L6 lists `workspaces.py` and `pty_terminal_manager.py`; L8 lists the PTY names; L5 lists `workspaces 3 > 1`.
- [ ] **Step 2: Accessor tests.** In `test_config_sections_typed_loaders.py`, test each single key, plus `test_workspace_pty_enabled_keeps_first_non_empty` against `_is_workspace_pty_enabled`: A blank, B `"1"` → True; A `"0"`, B `"1"` → False; A `" "`, B `"1"` → False. They fail first.
- [ ] **Step 3: Implement.** L6 and L8 pass, and the L5 workspaces line is gone. Then the stub-removal check.
- [ ] **Step 4: Gates.** G4: `Workspaces/`, `AuthNZ/test_websocket_route_auth_matrix.py`, `Agent_Orchestration/` tests that use `SubagentWorktreeService`. Then G1-G3, then the PR.

### Task R9a / R9b / R9c: endpoint monkeypatch drain

Rule for every site: patch where the code looks the name up at call time. If the endpoint bound `from x import y`, change it to `x.y(...)` (Review Focus 3). Drain the post-#3680 patches first. Rows: read values with `--tighten`, restore, hand-edit own rows only (ruling 10). Paste `--summary`.

- **R9a:**
  - `media/document_references` (mp 10/6, other 36/33): `Media/test_document_references.py`;
  - `media/ingest_jobs` 4/3: `test_media_ingest_job_dispositions.py`;
  - `media/listing` 6/2: `test_media_listing_page_contract.py`;
  - `media/navigation` 50/39: `test_navigation_snapshots.py` +9, `test_media_navigation_db_error_contracts.py` +2.
- **R9b:**
  - `embeddings_v5_production_enhanced` 7/3: `test_orchestrator_sse_lifecycle.py`;
  - `evaluations_embeddings_abtest` 9/5: `test_embeddings_abtest_definition.py`;
  - `evaluations_recipes` 2: `test_embedding_apply_audit.py`, `test_recipe_runs_api.py`;
  - `evaluations_unified` 26/18: `test_rag_judge_outcomes.py` +5, `test_ocr_scoring_contract.py` +2, `test_evaluation_admission.py` +1;
  - `feedback` 14/12: `RAG/test_feedback_endpoint_sanitization.py`;
  - `prompt_studio_evaluations` 9/4: `test_evaluation_persistence_api.py`;
  - `prompt_studio_optimization` 16/15: `test_optimizer_case_comparisons.py`;
  - `setup` 176/175: `test_embedding_install_selections.py`;
  - `vector_stores_openai` 60/50: `test_vector_stores_chunk_methods_stubbed.py` +5, `test_vector_stores_api_unit.py` +3, `VectorStores/integration/test_existing_media_embedding_imports.py` +2 [rv M9] [dr m14];
  - `media_embeddings` 20/17: `VectorStores/integration/test_existing_media_embedding_imports.py` +2, `Media/test_media_ux_contracts_adr143.py` +1.
- **R9c** (after R8a and R11):
  - `admin_rbac` 12/11: `Services/test_admin_roles_permissions_service_backend_selection.py`;
  - `characters_endpoint` 4/0: `test_character_exemplars_api.py` +3, `test_character_exemplar_search_backends.py` +1;
  - `chat_videos` 1: `test_video_tombstones_and_speculative_voice.py`;
  - `connectors` 10/9: `test_connector_routes_write_lock_sqlite.py`;
  - `flashcards` 3/2: `test_flashcard_export_pages.py`;
  - `monitoring` 10/9: `test_topic_monitoring.py`;
  - `notes` 12/10: `test_web_clipper_api.py`, `test_sync_v2_server_origin_capture.py`;
  - `notifications` 6/5: `test_notification_snooze_transactions.py`;
  - `paper_search` 3/1: `Research/test_doi_document_storage.py`;
  - `persona` 168/165: `test_persona_visuals_api.py`;
  - `prompts` 9/5: `test_prompt_export_files.py`;
  - `research` 18/17: `WebSearch/integration/test_websearch_endpoint.py` [rv M9] [dr m14];
  - `research_runs` 1: `test_research_run_io.py`;
  - `storage` 24/23 and `storage_user_files` 2: `VN_Assets/test_portability_api.py`;
  - `vn_scripts` 2: `test_vn_scripts_api.py`;
  - `voice_assistant` 18/16: `test_ws_integration.py`;
  - `watchlists` 32/28: `test_watchlist_reports_api.py`, `test_starter_lists_api.py`, `test_watchlists_ux_audit_contracts.py`;
  - delete the `audio/audio_presets.py` row.

  The `vn_assets` sites now belong to R11 (ruling 11).

- [ ] **Step 1: Red.** L5 lists this PR's modules.
- [ ] **Step 2: Drain.** Each listed file passes, with a stub-removal check per file. This PR's modules are gone from L5.
- [ ] **Step 3: Rows, `--summary`, then G1-G3, then the PR.**

### Task R10a: function trims and the 15 rows

**Files:**
- `audio_transcriptions:create_transcription` (947 → ≤946);
- `notes:import_notes` (412 → ≤410);
- `watchlists:create_output` (907 → ≤905);
- `Watchlists_DB.WatchlistsDatabase.ensure_schema` (773 → ≤772);
- `enhanced_web_scraping_service.WebScrapingService.process_web_scraping_task` (302 → ≤300: no row, so it must fit).

Each extracts a named helper covering at least the overage (Review Focus 4).

Then hand-edit `function_size_baseline.json` in place, 15 rows only [rv I8] [dr I1]:
- delete `claims_engine:HybridClaimVerifier.verify`;
- set the 10 headroom rows to `get_configured_providers` 648, `get_authnz_migrations` 440, `build_context_and_messages` 795, `ACPSessionsDB._upgrade_schema` 324, `_initialize_schema_postgres` 413, `verify_and_maybe_fix` 412, `_build_and_log_configs` 1913, `_afetch_aiohttp` 351, `_afetch_httpx` 422, `_fetch_httpx_response` 370;
- set the 4 trimmed rows to measured, including `create_transcription`'s `params` if `--tighten` shows it at 20.

Read the values with `--tighten` + `git diff -U0`, then `git checkout -- <file>` (ruling 10).

- [ ] **Step 1: Red.** L10 fails (3 handlers). `BACKLOG_TASK_FORMAT_BASE=origin/main $PT tldw_Server_API/tests/lint/test_function_size_ratchet.py::test_raised_function_ceilings_carry_a_new_reason` fails on 10 entries.
- [ ] **Step 2: Trims, then the 15 rows.** L10 and the release-base test pass; L9 lists only R10b's 5 functions.
- [ ] **Step 3: Gates.** G4: `Audio/test_audio_transcriptions_hotwords.py`, `Audio/test_http_quota_validation.py`, `Chatbooks/test_chatbooks_import_validation.py`, the `git grep -l -w import_notes -- tldw_Server_API/tests` hits, `Collections/test_items_and_outputs_api.py`, `Collections/test_output_publication.py`, `Watchlists/` (`-n 2`), `Services/test_phase5_crawl_outcomes.py`, `Services/test_phase5_webscraping_authorization.py`, `Collections/test_quick_ingest_dispatch.py`. Then G1-G3, then the PR.

### Task R10b: function splits

**Files:**
- `Collections_DB._create_schema_tables` (1251 → ≤1231): extract the DDL from #3882, #3901, #3909, #3960, #3972, #4025, #4212, #3974, #4406, #4425, #4431, #4216, #3938 and #4433 into `_create_<feature>_tables(self)` helpers. Call them at the same points, in the same order, on the same backend and connection.
- `eval_runner.EvaluationRunner._execute_rag_pipeline_run` (475 → ≤460).
- `agentic_chunker.agentic_rag_pipeline` (874 → ≤857).
- `Watchlists_DB.get_overview_summary` (308 → ≤300).
- In-app `test_sources_create_list_get_merge_bulk_update_delete_restore_and_isolation` (323 → ≤300). This shares its file with R1, in a different function [dr m16].
- Rows: hand-edit `_create_schema_tables`, `_execute_rag_pipeline_run` and `agentic_rag_pipeline` to measured (ruling 10).

- [ ] **Step 1: Red.** L9 lists the 5.
- [ ] **Step 2: Split** (Review Focus 4). L9 passes.
- [ ] **Step 3: Gates.** G4: `Collections/test_collections_schema_bootstrap.py`, `test_collections_owner_bootstrap.py`, `test_collections_postgres_bootstrap.py`, `Evaluations/test_rag_pipeline_runner.py`, `test_run_terminal_writes.py`, `test_evaluations_rag_pipeline_ephemeral_collection_expiry.py`, `RAG_NEW/integration/test_rag_agentic_api.py`, `test_rag_retrieval_owner.py`, `RAG_NEW/unit/test_agentic_chunker.py`, `test_agentic_bench_like_metrics.py`, `Watchlists/test_watchlists_ux_audit_contracts.py`, and the in-app module test. Then G1-G3, then the PR.

### Task R11: getters, cache move, vn_assets, Admin_Webhooks (b), test-mode and seam rows

**Files:**
- `api/v1/endpoints/flashcards.py:848` `get_scope()` → `request_scope: ScopeContext | None = Depends(get_scope)` in its route, as at line 2321, placed after `current_user`.
- `api/v1/endpoints/llamacpp.py:1238-1244` [rv I7] [dr I5]: rename the local `get_metrics` → `metrics_fn`. It is bound to `getattr(handler, "get_metrics", None)`, a per-request handler method, so this is a false positive and not a service.
- `api/v1/endpoints/vn_assets.py:1811` [rv M8] [dr I6]: `await get_storage_service()` → `await _storage_service()`, the module's existing lazy provider (164), so the call stays conditional on `checkpoint_version == 1`. R11 also drains the vn_assets monkeypatch row (9/5, the 4 patches in `VN_Assets/test_portability_api.py`, including 1056/1309). It changes `_storage_service` and `_generated_files_repo` to call `storage_quota_service.get_storage_service()` through the module attribute, and the tests patch that home. A first-party module-attribute call is still counted, so the getter count does not change from this; it falls by 1 from line 1811 only.
- `tests/lint/endpoint_getter_calls_baseline.json`: delete `media/document_references.py`. Set `api/v1/utils/cache.py` 3 → 5 and `media/navigation.py` 1 → 2, with the reason `"moved from api/v1/endpoints/media/document_references.py (#4223/#4259); get_cache_client() probes Redis, so it stays a lazy call"`. The move nets to zero (−3 + 2 + 1, ruling 5); the review confirmed 3/3/1 at 1ad009d256 and 0/5/2 at dev. Put both sets of numbers in the PR body.
- Admin_Webhooks (b), per the owner's ruling:
  - add `"TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK": "true"` to `_GUARDED_SEAMS` in `tests/Services/test_startup_test_runtime_guard.py`, and to the `test_guard_allows_e2e_seams_outside_production_without_pytest` parameter list (it pins "admin-ui unaffected") [dr m15];
  - add the key to `GUARDED_TEST_SEAM_KEYS` in `app/core/testing.py` as a switch seam;
  - `app/core/Admin_Webhooks/config.py:159-169`: delete the `ENABLE_ADMIN_E2E_TEST_MODE`, `TEST_MODE` and `PYTEST_CURRENT_TEST` conditions; the message becomes `"TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK requires TLDW_ADMIN_WEBHOOKS_ALLOW_HTTP_DEV outside production"`;
  - in `tests/Admin_Webhooks/test_domain_config_catalog.py`, `test_e2e_loopback_requires_every_test_gate` → `test_e2e_loopback_requires_the_http_dev_override`, with `required = {LOOPBACK, ALLOW_HTTP_DEV}`. Remove the three test-signal keys from `test_e2e_loopback_is_rejected_in_production`. Add `test_e2e_loopback_without_http_dev_is_rejected_in_production` [rv M15]: `ENVIRONMENT=production`, LOOPBACK true, no ALLOW_HTTP_DEV → `ValueError` matching `E2E_LOOPBACK`. This pins the loopback branch itself, because the HTTP-dev production check fires first in the existing test.
  - `Docs/Operations/Env_Vars.md:15` [rv M7]: add `TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK` to the list of seams refused in production, then refresh and include the Published diff.
- `tests/lint/test_mode_branch_baseline.json`: delete line 112; line 41 5 → 3; add `"core/Watchlists/source_preview.py": {"lines": 2, "predicates": 0, "reason": "moved from api/v1/endpoints/watchlists.py (#4417)"}` (net 0).
- `test_test_seam_env_reads_guarded.py` ALLOWLIST + `"GREATEST": (_NOT_A_SEAM, ("core/DB_Management/chacha/flashcard_store.py",)),`.

- [ ] **Step 1: Red.** L18 (this PR's lines), L19 and L20 fail; L5 lists `vn_assets 9 > 5`.
- [ ] **Step 2: Startup refusal first (ruling 1).** Add the key to `_GUARDED_SEAMS`. `test_guarded_seam_list_matches_core_testing` and `test_guard_refuses_an_armed_seam_in_production_even_under_pytest[TLDW_ADMIN_WEBHOOKS_E2E_LOOPBACK]` fail. Add it to `GUARDED_TEST_SEAM_KEYS`: the file passes.
- [ ] **Step 3: Webhook tests, then the gate.** Only the rewritten `…requires_the_http_dev_override` fails first; the other two pass on both sides (dr m15, rv M15). Delete the three conditions: `Admin_Webhooks/` passes.
- [ ] **Step 4: Getters, the vn_assets drain, rows and docs.** L19 and L20 pass. L18 passes once R6b has landed. The vn_assets line is gone from L5. Run a stub-removal check on `test_portability_api.py`.
- [ ] **Step 5: Gates.** G4: `Admin_Webhooks/`, `Services/test_startup_test_runtime_guard.py`, `Flashcards/test_adr144_srs_lifecycles.py` [dr m15], `VN_Assets/` (`-n 2`; it includes `test_portability_api.py` and `test_vn_assets_api.py`, whose `storage_quota_service` patches now reach `_storage_service` and `_generated_files_repo`) [rr m-5], `Watchlists/`, and the llamacpp endpoint tests from `git grep -l -F 'endpoints.llamacpp' -- tldw_Server_API/tests` [dr m15]. Then G1-G3, then the PR.

## Release gate (controller, not a PR)

Once every PR has merged, on a fresh `origin/dev`:
- `$PT tldw_Server_API/tests/lint` must be all green;
- `BACKLOG_TASK_FORMAT_BASE=origin/main $PT tldw_Server_API/tests/lint` must be all green. If other dev work reopens a headroom hit, one closing PR hand-edits the named rows;
- RL step 7's lane run;
- the rulings' local pass over the triage's "not verifiable read-only" list.

## Backlog layout

Parent: **TASK-13950.231** "Burn down the dev ratchet drift so the dev→main release passes". Labels: ci, tests, follow-up. Description: scope from the rulings, a link to this plan, and the out-of-scope list below. One AC per PR:

1. RL: rag-pipeline lane and RAG pins green (L14-L16; rag_pipeline_types ×3, knowledge_qa ×6, restricted_postgres ×2, post_verifier ×5; flashrank per Step 0; TASK-16154 folded or confirmed separate)
2. R1: unmoderated, scope predicate and keyword ratchets green (L11, L12, L17, L21)
3. R2a: five new ChaCha methods live in stores; store private reaches go through ctx
4. R2b: the ten new ChaCha delegations are gone; surface ratchet green (L2)
5. R3a: chat, chatbook, sync and citations callers reach ChaCha stores directly
6. R3b: persona, notes and agent callers reach ChaCha stores directly; delegated-callers ratchet green (L1)
7. R4: no DB_Management import closes a cycle (L4)
8. R5: the ten new persistence→domain imports are gone (module moves per ruling 8)
9. R6a: the ACP session event-bus registry lives in core (L3)
10. R6b: ACP routes take the control hub and a lazy runner factory by Depends
11. R7a: core no longer imports services for Admin_Webhooks, File_Artifacts, the MCP resolver or VN preflight
12. R7b: services→schemas, LLM_Calls→Chat and the two endpoint→endpoint edges are gone
13. R7c: the BYOK own-key helpers live in core; layering ratchet green (L13)
14. R8a: new env reads go through config_sections; Sandbox Docker fingerprint entry per ruling 7 (L7)
15. R8b: PTY settings are typed, and the child env is built without counted reads; env-read and env-docs ratchets green (L6, L8)
16. R9a: media endpoint patches drained
17. R9b: evaluation, vector, embeddings, prompt-studio, feedback and setup endpoint patches drained
18. R9c: remaining endpoint patches drained; endpoint-monkeypatch ratchet green (L5)
19. R10a: route-handler ceilings green; function-size headroom passes at the release base (L10)
20. R10b: function-size ratchet green (L9)
21. R11: getters ratchet green (L18); the Admin_Webhooks E2E loopback is a guarded test seam (owner ruling 1); test-mode and seam ratchets green (L19, L20)

## Out of scope

- The optional test-quality baseline shrink: later and separate, per the rulings.
- The other failures in TASK-13950.222 PR L2's full-suite run: Evaluations (~45 failed plus 22 errors), Workflows adapters ×18, `test_chat_grammar_unit` ×1 and Docs ×3. They are not ratchets and are not in the rag-pipeline lane, and this plan did not examine them.
- TASK-16154, if RL step 6 shows the hang has a different root cause. It then blocks the release separately.
