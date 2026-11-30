# Web Scraping Phase 6 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Separate the live WebSearch provider implementations from the live workflow without changing caller behavior.

**Architecture:** Move the existing request and parser pairs first while `WebSearch_APIs` still runs the workflow. Then move dispatch and workflow into `search` and keep `WebSearch_APIs` as a compatibility module. Use the canonical article scraper as before; there is no parallel capture path.

**Tech Stack:** Existing Python, pytest, FastAPI TestClient, checked HTTP client, and governed Web Scraping runtime. No new dependencies.

**Spec:** [Approved Phase 6 design](../specs/2026-11-29-web-scraping-phase-6-search-provider-split-design.md). **Tracking:** Implementation TASK-15854; planning TASK-15703; design TASK-15702. **Status:** Approved for subagent-driven execution on 2026-11-30.

## Global Constraints

- Leave `tldw_Server_API/app/core/WebSearch/`, `Web_Scraping/preflight/`, and `Web_Scraping/orchestration/` unchanged. Leave the RAG prefetch double-parse fix out of Phase 6. Do not make its blank result a required contract.
- Preserve the facade's existing callable signatures, defaults, sync/async behavior, provider list and stubs, request wire formats, returned shapes, budgets, warning and error handling, redaction, configuration precedence, and existing request/LLM usage contexts.
- Preserve the exact Searx authority in ADR-090. Neither a returned URL nor another provider gets that authority. No policy, test, or threshold is weakened.
- No provider registry, extra transport, browser hook, dependency, feature flag, new API/config fields, import migration for callers, or cleanup of the legacy package.
- Move definitions rather than rewriting behavior. Characterization tests must pass before a move; an added ownership test should fail before and pass after the move. Mock existing I/O collaborators, not the function under test. No live provider calls or credentials.
- Perform each move with the needed test patch-target changes and CI metadata in the same commit. Refresh both import inventories when tracked imports change. Do not disable tests or use `--no-verify`.

**ADR check:** No new ADR. The [refactor roadmap](../specs/2026-07-03-web-scraping-refactor-design.md) already sets these module owners. [ADR-090](../../ADR/090-configured-searx-egress-policy.md) remains authoritative for Searx, and [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md) remains authoritative for crawl and process-local jobs.

## Review Focus

- A relevant result with preflight enabled is captured through the real article pipeline exactly once; raw search does no capture, and a failed capture still uses the snippet (Task 2).
- Direct parsing takes a provider-shaped response; normal dispatch already returns normalized data. Keep both callable paths distinct (Task 2).
- Searx reads current server configuration before granting scope in either response mode. Keep the existing stale-cache and provider-versus-capture denial assertions (Task 6).
- Empty config values still follow the Serper alias order. An explicit false 4chan archive option still wins and the string `enabled` does not turn it on (Tasks 7 and 8).
- A disconnect stops work between results; cancelling the active task still propagates without converting cancellation to snippet fallback (Task 2).

## File Ownership

Paths in the following table are relative to `tldw_Server_API/app/core/Web_Scraping/`.

| Path | Owns |
| --- | --- |
| `search_support.py` | Existing shared config cache, provider guard and common helpers actually needed across the facade, providers, and workflow. No new state beyond the moved cache. |
| `search_providers/{kagi,tavily,exa,firecrawl,google,brave,duckduckgo,searx,serper,fourchan}.py` | One existing request/parser pair and its provider-specific helpers per module. |
| `search/dispatch.py` | Existing `perform_websearch`, `process_web_search_results`, and the placeholder branches/helpers needed by dispatch. |
| `search/workflow.py` | Existing query, discussion, selection, relevance, and aggregation behavior. No provider wire parsing. |
| `WebSearch_APIs.py` | Existing imports and callables re-exported from their owners; no workflow back-edge or second implementation. |

At each checkpoint run the tests named in that task plus the new Phase 6 cases in
`tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py` and
`tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py -k phase6`
once they exist. Run the two selections independently so `-k` does not deselect
the other suite. Expected: no failures, no new skips, clean `git diff --check`.
For an ownership red check, run
`python -m pytest -q tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py -k <case>`
before its move; expect the new owner to be absent, not a fixture or dependency error.
Review and commit only task-owned files after the checkpoint is green.

## Stage 1: Baseline And Observable Contracts

- **Goal:** Establish trustworthy evidence before moving production code.
- **Success Criteria:** Exact import inventory is green; new end-to-end and direct-call fixtures pass against the existing code.
- **Tests:** Exact import inventory, raw/aggregate endpoint flow, normalized results, and both cancellation modes.
- **Status:** In Progress

### Task 1: Verify the implementation base and repair generated inventory

**Files:** `Docs/Design/web_scraping_refactor_import_inventory.json`, `Docs/Design/WebScraping_Refactor_Import_Inventory.md`. Use `Helper_Scripts/web_scraping_refactor_inventory.py`; no application edits.

**Interface:** The two generated files must describe the current paths, lines, and imported names. Later tasks run the same generator after tracked import changes.

- [ ] **Record the base.** Start execution on a clean isolated branch containing the approved docs on a freshly fetched `dev`; record that upstream commit as `PHASE6_BASE`. Verify backlog IDs and upstream changes before editing. Activate the existing project venv; for this linked checkout use `source "$(git rev-parse --path-format=absolute --git-common-dir)/../.venv/bin/activate"` if there is no worktree venv.
- [ ] **Record execution tracking.** Before any implementation file edits, find or create one implementation Backlog task through backlog-py and link this plan. Pin the exact `PHASE6_BASE`, task ID, and each worker's starting commit in the shared execution ledger. Run workers serially from the prior reviewed checkpoint.
- [ ] **Check the inventory.** Run `python -m pytest -q tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py::test_import_inventory_artifact_matches_current_import_surface`. On the reviewed snapshot this failed with shifted source lines and an unrecorded moderation test import; verify current differences rather than assuming it still fails.
- [ ] **Regenerate only if stale.** Run `python Helper_Scripts/web_scraping_refactor_inventory.py --root . --json Docs/Design/web_scraping_refactor_import_inventory.json --markdown Docs/Design/WebScraping_Refactor_Import_Inventory.md`. Inspect both diffs against actual imports.
- [ ] **Verify the baseline.** Rerun the exact test; expect one pass. Do not change import scanning or product code to make a stale snapshot pass.
- [ ] **Commit only the generated pair**, if changed.

### Task 2: Pin request, result and preflight boundaries

**Files:** Add `tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py`; extend `tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py` using its `client_with_user` fixture. Use the existing article/preflight fixtures as references, not copies of the production workflow.

**Interfaces:** Call `POST /api/v1/research/websearch`, the existing `perform_websearch(...)` dispatcher, and `process_web_search_results(search_results: dict, search_engine: str) -> dict` via the facade. Call the existing async relevance entry point for disconnect/cancellation. Retain `orchestration.scrape_article` and `preflight.facade.run_preflight` on the real route.

- [ ] **Add `test_phase6_route_preserves_preflight_handoff`.** Use the Kagi request with stubbed checked I/O returning `{"data": [{"t": 0, "title": "Fixture", "url": "https://example.test/article", "snippet": "Snippet"}]}` and deterministic LLM replies selecting that result. In test config set `web_scraper_default_backend="httpx"`, `web_scraper_preflight_analyzers=True`, `web_scraper_preflight_include_results=True`, and `web_scraper_preflight_enable_external_tools=False`. Use deterministic resolver and probe I/O fixtures; wrap the real context builder with `PreflightAdapterOverrides` and return a static article HTML fixture at `DefaultFetchClient.fetch`. Spy on, but still call, the actual preflight facade. Assert `status_code == 200` in both modes, zero preflight and capture calls for `aggregate=False`, and one preflight call and one capture for the selected URL with `aggregate=True`. Assert captured fixture text in `relevant_results[*].original_content` and no new `preflight_analysis` field in the WebSearch response.
- [ ] **Add `test_phase6_capture_failure_keeps_snippet`.** Keep the selected target admitted and use an existing terminal fetch failure (for example `ArticleFailure("response_too_large", "fetch")`) at the I/O fixture. Assert snippet fallback and that article browser acquisition was not called. The `httpx` backend choice alone does not disable Playwright fallback; the fixture must never launch a real browser. Supply a valid `relevance_analysis_llm` in aggregate endpoint requests.
- [ ] **Add `test_phase6_raw_parse_and_dispatch_are_distinct`.** Use the DuckDuckGo wire row `{"title": "Fixture", "href": "https://example.test/article", "body": "Snippet"}` through `process_web_search_results`; assert `(item["url"], item["content"]) == ("https://example.test/article", "Snippet")`. Drive actual DuckDuckGo dispatch with fixture HTML at the provider fetch boundary; assert the same normalized values and `result_count == 1` when requesting one. Keep the separate direct parser contract, not an assertion that it can parse its own output. Keep existing engine-alias, stub, request schema, and partial-error assertions.
- [ ] **Add disconnect and cancellation cases.** `test_phase6_disconnect_stops_before_next_result` sets the supplied event after capture of the first of two eligible results starts, lets that capture finish, and asserts that only the first is captured and retained. `test_phase6_task_cancel_is_not_snippet_fallback` cancels the relevance task while a capture I/O fixture is waiting and asserts `pytest.raises(asyncio.CancelledError)`. Use events, not sleep or real network.
- [ ] **Run characterization.** Run `python -m pytest -q tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py tldw_Server_API/tests/WebSearch/test_search_result_budget.py` and `python -m pytest -q tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py -k phase6`. Expect green on the unchanged product, with a required 200 response rather than the existing smoke tests' permissive network-failure statuses.
- [ ] **Commit test evidence.** Refresh the inventory if these tests change tracked imports; commit tests and that metadata only.

## Stage 2: Kagi Pilot

- **Goal:** Establish one no-back-edge extraction before repeating it.
- **Success Criteria:** Kagi still uses the same config snapshot, checked transport, and parser; the facade still exports the same callables.
- **Tests:** Kagi request/parser, shared cache identity, denied transport, and Stage 1 tests.
- **Status:** Not Started

### Task 3: Move Kagi and its shared dependencies

**Files:** Create `search_support.py`, `search_providers/__init__.py`, `search_providers/kagi.py` under Web Scraping; modify `WebSearch_APIs.py`, `test_phase6_compatibility.py`, and affected owner patches in `test_websearch_core.py` and `tldw_Server_API/tests/WebScraping/test_config_cache_and_limits.py`.

**Interfaces:** Shared `get_loaded_config() -> dict[str, Any]` (same lazy one-entry cache); existing provider policy helper signatures and `_set_processing_error(output_dict: dict[str, Any], message: str) -> None`. Kagi exports `search_web_kagi(query: str, limit: int = 10) -> dict` and `parse_kagi_results(raw_results: dict, output_dict: dict) -> None`. Re-export existing facade names.

- [ ] **Add `test_phase6_kagi_uses_shared_config`.** Assert the facade and Kagi use the same loader/cache object and the facade's Kagi adapter/parser are the moved callables. Run the case before extraction; expect failure because the new owners do not exist.
- [ ] **Move only the required dependencies.** Move the existing cache, noncritical exception tuple, provider policy decision/enforcement, and parser error helper into `search_support.py`, using the existing `outbound_policy` and HTTP client. Move the Kagi pair verbatim and have the facade import it. No reverse import from either new module.
- [ ] **Retarget the cache and circuit-breaker tests.** Patch `load_and_log_configs` where the shared cached function looks it up, and clear its one shared cache around fixture overrides. Keep the assertions and facade call sites; do not add a compatibility hook for patching.
- [ ] **Verify the pilot.** Run `python -m pytest -q tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py tldw_Server_API/tests/WebSearch/test_websearch_core.py::test_search_web_kagi_uses_correct_endpoint tldw_Server_API/tests/WebSearch/unit/test_parsers.py::test_parse_kagi_results_minimal tldw_Server_API/tests/Security/test_websearch_egress_guard.py` and the Stage 1 route case. Expect green with the same URL, headers, query/limit and result projection; when denied, no fetch.
- [ ] **Verify shared setup.** Run `python -m pytest -q tldw_Server_API/tests/WebScraping/test_config_cache_and_limits.py`. Confirm imports in both orders with no provider I/O and one cache.
- [ ] **Commit the pilot** with inventory updates if needed.

## Stage 3: Remaining Providers

- **Goal:** Move the remaining live provider pairs, leaving dispatch and workflow in the facade until parity holds.
- **Success Criteria:** Every batch passes offline tests and the same-scope, same-budget CI checks before the next move.
- **Tests:** Relevant request/parser/egress tests from each task plus Stage 1 cases.
- **Status:** Not Started

### Task 4: Move Tavily, Exa and Firecrawl

**Files:** Create `search_providers/tavily.py`, `exa.py`, and `firecrawl.py`; modify the facade, `search_support.py` if needed for the existing `extract_domain`, and the relevant WebSearch tests.

**Interfaces:** Keep the `search_web_<provider>` and `parse_<provider>_results` definitions and raw result/error forms for the three providers unchanged, including optional parameters and parser mutation.

- [ ] **Add `test_phase6_json_provider_requests`** using mocked `http_client.fetch_json`. Assert each adapter sends POST and gives its raw fixture payload back unchanged. For two requested results, assert Tavily keeps `max_results=2`, include/exclude domains and timeout 15; Exa keeps `numResults=2`, `text=True`, domain and location options and timeout 20; Firecrawl keeps `limit=2`, country/date options and timeout 20. Use synthetic keys. Run these cases before moving.
- [ ] **Add `test_phase6_json_provider_exports`** for adapter and parser re-exports; verify red for the absent owners.
- [ ] **Move the pairs.** Keep request builders and parsing unchanged. Move the single existing `extract_domain` definition to the shared owner, since both relocated and unmoved providers use it; keep the facade import.
- [ ] **Verify the batch.** Run `python -m pytest -q tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py` and `python -m pytest -q tldw_Server_API/tests/WebSearch/test_websearch_core.py -k tavily`. Expect green including the Stage 1 cases.
- [ ] **Commit the verified JSON providers** with applicable metadata.

### Task 5: Move Google, Brave and DuckDuckGo

**Files:** Create `search_providers/google.py`, `brave.py`, and `duckduckgo.py`; modify the facade, shared support as needed, and the existing request, header and sanitizer tests.

**Interfaces:** Same adapter/parser callables, `brave_http_get` and `extract_domain` facade names. The DuckDuckGo adapter still returns wire rows with `href/body`; the parser still projects `url/content`.

- [ ] **Add `test_phase6_profiled_provider_exports`.** Assert adapter/parser identity through the facade for all three providers. Expect red before the moves. Run the raw/normalized DuckDuckGo test from Task 2 unchanged.
- [ ] **Move the pairs.** Keep Google filters and log redaction, Brave modes and headers, and DuckDuckGo pagination, early exits, and response closure. Relocate only existing browser header, close or redaction helpers that now have multiple owners.
- [ ] **Verify the batch.** Run `python -m pytest -q tldw_Server_API/tests/WebSearch/unit/test_parsers.py tldw_Server_API/tests/WebSearch/test_websearch_core.py tldw_Server_API/tests/Web_Scraping/test_websearch_headers.py tldw_Server_API/tests/Web_Scraping/test_phase3_3_sanitizers.py tldw_Server_API/tests/Security/test_websearch_egress_guard.py` and the Stage 1 tests.
- [ ] **Commit the verified batch** with any updated inventory.

### Task 6: Move Searx with its precise scope

**Files:** Create `search_providers/searx.py`; modify the facade, `tldw_Server_API/tests/lint/test_http_usage_guard.py` and the three existing Searx suites. Keep ADR-090 untouched.

**Interfaces:** Same `search_web_searx` parameters, including `searx_url` and `json_mode=False`; same `parse_searx_results` and `parse_html_search_results_generic` facade exports.

- [ ] **Add `test_phase6_searx_exports`** for the request and both parser names, red before the move. Keep the same real policy and checked-transport assertions in `test_searx_configured_endpoint.py`, including its test for stale cached config.
- [ ] **Move the Searx code and allowlist entry together.** Keep current server-config resolution, both modes, and the exact scope passed to both precheck and checked fetch. Move the file-specific allowance to the Searx owner, not a shared package; remove the obsolete entry. Leave the fresh loader separate from `get_loaded_config`.
- [ ] **Verify Searx.** Run `python -m pytest -q tldw_Server_API/tests/Web_Scraping/test_searx_configured_endpoint.py tldw_Server_API/tests/Web_Scraping/test_searx_html_results.py tldw_Server_API/tests/Web_Scraping/test_websearch_searx_json.py tldw_Server_API/tests/lint/test_http_usage_guard.py` and Stage 1 checks. Expect identical policy and result outcomes.
- [ ] **Commit the provider and its exact scope record together** with applicable inventory updates.

### Task 7: Move Serper without altering config precedence

**Files:** Create `search_providers/serper.py`; modify the facade, `env_read_baseline.json` under `tldw_Server_API/tests/lint/`, and the existing Serper core/compatibility tests.

**Interfaces:** Same Serper request/parser callables, defaults, filters and date mapping; same call-time fallbacks from explicit override, config, first env alias, second env alias, then existing default/error.

- [ ] **Pin precedence in `test_phase6_serper_config_precedence`** with synthetic values. Assert explicit values win, configured values beat aliases, the second alias works when the first is empty, and a missing key produces the existing failure. Use existing checked transport test doubles and keep the raw parser test. Add `test_phase6_serper_exports` as a red ownership check before moving.
- [ ] **Move Serper.** Move the request, parser and query/date helpers. Transfer exactly four call-time env reads to the new module with a move-only reason and reduce the facade ceiling by four.
- [ ] **Verify Serper.** Run `python -m pytest -q tldw_Server_API/tests/lint/test_env_read_ratchet.py tldw_Server_API/tests/lint/test_env_vars_docs_ratchet.py` and `python -m pytest -q tldw_Server_API/tests/WebSearch/test_websearch_core.py tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py -k serper`, plus Stage 1 checks.
- [ ] **Commit Serper, its env-read record, and applicable inventory updates.**

### Task 8: Move 4chan with archive and failure behavior intact

**Files:** Create `search_providers/fourchan.py`; modify the facade, `tldw_Server_API/tests/lint/env_read_baseline.json`, `tldw_Server_API/tests/lint/test_private_coercion_ratchet.py`, and the applicable tests, including `tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py`.

**Interfaces:** Same `search_web_4chan(search_query: str, result_count: int = 10, search_params: dict[str, Any] | None = None) -> dict[str, Any]` and existing parser. Preserve live/archive merging, bounds, ordering, and warning/error distinctions.

- [ ] **Pin `test_phase6_archive_option_precedence`.** In offline request fixtures, assert explicit `False` wins over configured `True`, `"enabled"` does not enable archive requests, and `"yes"` does when selected by the existing precedence. Add `test_phase6_fourchan_exports` as a red ownership check. Keep existing archived-limit and partial-vs-total failure assertions.
- [ ] **Move 4chan.** Move the provider's helpers with the pair. Use the existing scalar coercion for non-string values and retain the archive flag's original truthy string vocabulary `1, true, yes, on, y` in a provider-local predicate shared by the three existing call sites. Do not broaden it with the common parser's `enabled` token. Remove the obsolete private-coercer record; transfer exactly three call-time env reads with a move-only reason and remove the facade's remaining env-read entry.
- [ ] **Verify 4chan.** Run `python -m pytest -q tldw_Server_API/tests/lint/test_env_read_ratchet.py tldw_Server_API/tests/lint/test_env_vars_docs_ratchet.py tldw_Server_API/tests/lint/test_private_coercion_ratchet.py` and `python -m pytest -q tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py -k '4chan or fourchan or archive_option'`. Re-run Stage 1 cases before committing.
- [ ] **Verify the real adapter.** Retarget existing fixture mocks to the provider's actual config binding. Run `python -m pytest -q tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py -k 4chan` for archive, deduplication, and board failure behavior; the dispatch-stubbed endpoint cases do not replace this gate.
- [ ] **Commit 4chan and the corresponding env/coercion records** with applicable inventory updates.

## Stage 4: Move The Workflow

- **Goal:** Move the remaining live search orchestration after all providers have parity.
- **Success Criteria:** Facade users and the new internal owners see the same results, accounting and cancellation. No back-edge imports.
- **Tests:** Facade imports, exact module gates, real analyzer handoff, and consumer suites.
- **Status:** Not Started

### Task 9: Move dispatch and workflow without reimplementing either

**Files:** Create `search/__init__.py`, `search/dispatch.py`, `search/workflow.py`, and `tldw_Server_API/tests/Web_Scraping/test_phase6_architecture.py`; modify the facade, `tldw_Server_API/tests/lint/function_size_baseline.json`, `tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py`, and affected tests that patch moved bindings.

**Interfaces:** Copy existing signatures for `perform_websearch`, `process_web_search_results`, `generate_and_search(question: str, search_params: dict) -> dict`, `analyze_and_aggregate(..., cancel_event: asyncio.Event | None = None) -> dict`, `search_result_relevance`, `search_discussions`, `review_and_select_results`, and `aggregate_results(...)`. Keep the facade's used LLM helpers, types, stubs and direct provider names. The real endpoint keeps its facade calls.

- [ ] **Add `test_phase6_workflow_exports`** asserting facade function identities with new owners, sync/async classification and original defaults. Run before moving and expect missing owners; keep the Stage 1 tests green.
- [ ] **Add the final import-direction test.** Use the graph pattern from `test_phase5_architecture.py`. Assert providers never import `search` or the facade, and `search` never imports the facade or parallel legacy module. In clean Python processes test facade-first and canonical-first imports; require the same Kagi, dispatch and aggregate callables and one lazy config owner without provider I/O.
- [ ] **Move the implementations.** Put existing dispatch and normalization, with the Baidu/Yandex placeholder helpers they call, in `dispatch.py`. Move the workflow into `workflow.py`, including discussion filters, LLM helpers, result fallback and preflight call site. Dispatch imports providers; workflow imports dispatch and the existing canonical scrape API. The facade only re-exports moved behavior and preserves observed imports; update tests to patch the owning module or existing collaborators, never add hooks. Transfer the existing `aggregate_results` 317-line, four-parameter ceiling using the ratchet's `moved from` reason; no size increase.
- [ ] **Verify the move and import direction.** Run the Stage 1 tests and `python -m pytest -q tldw_Server_API/tests/WebSearch/test_websearch_core.py tldw_Server_API/tests/WebSearch/unit/test_request_schema.py tldw_Server_API/tests/WebSearch/unit/test_aggregate_results_schema.py tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py tldw_Server_API/tests/Web_Scraping/test_phase6_architecture.py tldw_Server_API/tests/lint/test_function_size_ratchet.py`. Test mocked endpoints only; do not run a provider smoke against a live provider.
- [ ] **Recheck the circuit breaker.** Retarget `chat_api_call` doubles in `test_config_cache_and_limits.py` to the workflow owner. Rerun that file with its original cache and circuit-breaker assertions.
- [ ] **Verify real consumers.** Run `python -m pytest -q tldw_Server_API/tests/Moderation/surfaces/test_direct_adapter_migrations.py tldw_Server_API/tests/RAG/test_web_fallback.py tldw_Server_API/tests/RAG_NEW/integration/test_research_agent_loop.py tldw_Server_API/tests/Research/test_research_provider_adapters.py tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py tldw_Server_API/tests/Workflows/adapters/test_research_adapters.py`. Expect unchanged search handoffs and LLM accounting.
- [ ] **Commit the verified workflow and compatibility exports** with the exact size entry and refreshed inventory.

## Stage 5: Certify The Split

- **Goal:** Verify the whole branch without expanding the refactor scope.
- **Success Criteria:** Existing protected source is unchanged; offline tests, inventory, lint and scoped security checks pass.
- **Tests:** Dependency direction in both import orders and the full set of affected defensive and compatibility gates.
- **Status:** Not Started

### Task 10: Verify layering and publish the ownership docs locally

**Files:** `tldw_Server_API/app/core/Web_Scraping/README.md` and existing import inventory pair if regeneration is needed. Do not change the parallel legacy README or implementation.

- [ ] **Verify protected scope.** Run `git diff --exit-code "$PHASE6_BASE" -- tldw_Server_API/app/core/WebSearch/ tldw_Server_API/app/core/Web_Scraping/preflight/ tldw_Server_API/app/core/Web_Scraping/orchestration/ tldw_Server_API/app/core/RAG/ tldw_Server_API/app/api/v1/endpoints/research.py`. Expect no diff.
- [ ] **Update the live ownership docs** and verify the current generated inventory with Task 1's exact test.
- [ ] **Run final gates.** Run the Stage 1 route/boundary suite, affected provider and consumer suites from Tasks 3-9, `test_phase3_article_preflight_facade.py`, `test_phase4_article_orchestration.py`, `test_phase5_preflight_fetch_ownership.py`, and the new layering test. Run `python Helper_Scripts/ci/check_shard_coverage.py --ci-file .github/workflows/ci.yml`, the Backlog ID and format checks, Ruff and normal pre-commit checks for touched files.
- [ ] **Run scoped Bandit.** Run `python -m bandit -r tldw_Server_API/app/core/Web_Scraping/search tldw_Server_API/app/core/Web_Scraping/search_providers tldw_Server_API/app/core/Web_Scraping/search_support.py tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py -f json -o /tmp/phase6-websearch-bandit.json`. Compare to the original moved scope; no new findings, omissions or bypasses. Record existing skips and any unrelated baseline issue explicitly.
- [ ] **Close the local execution checkpoint.** Record concrete test receipts and changes by stage in Backlog. Commit the scoped closeout after verification. Review the whole branch against the spec before asking for publication; do not push, open or merge a PR under plan-only approval.
