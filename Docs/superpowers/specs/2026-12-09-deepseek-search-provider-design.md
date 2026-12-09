# DeepSeek Web Search Provider & Canonical Backend Search Engine Registry

- **Status:** Approved for implementation planning on 2026-12-09
- **Backlog:** `TASK-16146`
- **Baseline:** `origin/dev` at `7298ce5032`
- **ADR Check:** **ADR required: yes** — proposed `Docs/ADR/152-canonical-backend-search-engine-registry.md` (branch-local number verified against `origin/dev` and open PRs; verify again before merge). This change introduces a single canonical backend search-engine capability registry shared across REST, MCP, Deep Research, Workflows, and `Utils`, and establishes the `WebSearchValidationError` vs server-config error boundary, while following [ADR-026](../../ADR/026-security-outbound-egress-and-ssrf-policy.md) and [ADR-090](../../ADR/090-configured-searx-egress-policy.md) unchanged (and staying compatible with proposed [ADR-148](../../ADR/148-reviewed-outbound-destinations-and-privacy-modes.md)).

## Intent

Add support for DeepSeek's official standalone Web Search API (`POST https://api.deepseek.com/v1/tools/search`) as a first-class backend search engine provider (`engine="deepseek"`) across all live server surfaces, and eliminate multi-file engine allowlist drift by consolidating backend search-engine metadata behind a canonical registry module.

### In Scope
- Core search provider module `tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py` and dispatch/facade integration (`search/dispatch.py`, `search/workflow.py`, `WebSearch_APIs.py`).
- Canonical backend search-engine capability registry (`tldw_Server_API/app/core/Web_Scraping/search/registry.py`) consumed by:
  - REST `/api/v1/research/websearch` ([websearch_schemas.py](../../../tldw_Server_API/app/api/v1/schemas/websearch_schemas.py), [research.py](../../../tldw_Server_API/app/api/v1/endpoints/research.py))
  - MCP `web.search` ([web_search_module.py](../../../tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py)) and transitively `web.research` ([web_research_module.py](../../../tldw_Server_API/app/core/MCP_unified/modules/implementations/web_research_module.py))
  - Deep Research ([Research/providers/config.py](../../../tldw_Server_API/app/core/Research/providers/config.py), [Research/providers/web.py](../../../tldw_Server_API/app/core/Research/providers/web.py))
  - Workflows ([Workflows/adapters/rag/_config.py](../../../tldw_Server_API/app/core/Workflows/adapters/rag/_config.py), [Workflows/adapters/rag/search.py](../../../tldw_Server_API/app/core/Workflows/adapters/rag/search.py))
  - Global catalog ([Utils.py](../../../tldw_Server_API/app/core/Utils/Utils.py))
  - RAG web-search fallback (already passes free-form `web_search_engine` to `perform_websearch`, gaining `"deepseek"` automatically)
- Configuration, environment variable precedence, key migration mapping, and log redaction ([config.py](../../../tldw_Server_API/app/core/config.py), [config.txt](../../../tldw_Server_API/Config_Files/config.txt), [provider_key_migration.py](../../../tldw_Server_API/Config_Files/provider_key_migration.py), [search_support.py](../../../tldw_Server_API/app/core/Web_Scraping/search_support.py)).
- Module documentation updates ([Web_Scraping/README.md](../../../tldw_Server_API/app/core/Web_Scraping/README.md)) and compatibility import inventory refresh.

### Out of Scope
- DeepSeek Fetch API (`POST https://api.deepseek.com/v1/tools/fetch`) or article scraper backend changes.
- Frontend WebUI and browser extension search-provider pickers (`apps/packages/ui/`).
- Legacy `tldw_Server_API/app/core/WebSearch/Web_Search.py` package (kept unchanged per `Web_Scraping/README.md`).
- Expanding unrelated engines into surfaces that currently exclude them (e.g., `4chan` stays REST-only; `exa`/`firecrawl` stay unchanged in Deep Research).

---

## Approaches Considered

| Approach | Trade-off |
| --- | --- |
| **A.** Modular `search_providers/deepseek.py` + targeted DeepSeek options across existing hardcoded allowlists | Smallest blast radius, but keeps six separate backend allowlists that drift on future provider additions. |
| **B. (Selected)** Approach A + unify backend search-engine allowlists into a shared canonical registry (`Web_Scraping/search/registry.py`) | Eliminates multi-file engine drift across REST, MCP, Deep Research, Workflows, and `Utils` while preserving each surface's existing exclusions via explicit capability flags. |
| **C.** Minimal config-only DeepSeek options (no per-request `need_content` override or `ori_question` plumbing) | Zero schema additions beyond engine name, but callers cannot opt into `need_content=True` per request and sub-query workflows lose `ori_question` context. |

---

## Section 1: Canonical Backend Search Engine Registry

**New module:** `tldw_Server_API/app/core/Web_Scraping/search/registry.py`

### Isolation & Import Constraints
- Pure Python stdlib only (`dataclasses`, `types.MappingProxyType`, `typing`). Zero internal `tldw_Server_API` imports.
- Both `Web_Scraping/__init__.py` and `Web_Scraping/search/__init__.py` are import-free, so `Utils.py` and all higher layers can import `Web_Scraping.search.registry` with zero circular imports and zero startup I/O.
- `Web_Scraping/search` is in `NEW_INTERNAL_PACKAGES` (`Helper_Scripts/web_scraping_refactor_inventory.py`), so `registry.py` must never import legacy wrapper modules (`WebSearch_APIs`, `Article_Extractor_Lib`, `enhanced_web_scraping`).

### Data Model & Helpers
```python
@dataclass(frozen=True, slots=True)
class SearchEngineSpec:
    name: str
    aliases: tuple[str, ...] = ()
    status: Literal["implemented", "stub", "deprecated"] = "implemented"
    rest_allowed: bool = True
    mcp_allowed: bool = False
    deep_research_allowed: bool = False
    workflow_allowed: bool = True
    global_catalog: bool = True
```

Exported constants and helpers:
- `SEARCH_ENGINE_REGISTRY: Mapping[str, SearchEngineSpec]` (immutable `MappingProxyType`)
- `SEARCH_ENGINE_ALIASES: Mapping[str, str]` (e.g., `{"searxng": "searx"}`)
- `normalize_search_engine_name(value: str) -> str` (strips, lowercases, resolves `SEARCH_ENGINE_ALIASES`)
- `get_engines_for_surface(surface: Literal["rest", "mcp", "deep_research", "workflow", "global"]) -> tuple[str, ...]` (returns canonical engine names only in deterministic order)
- `get_workflow_schema_engine_values() -> tuple[str, ...]` (canonical workflow engines plus their aliases such as `"searxng"`, used for Pydantic JSON-schema `enum` generation)

### Surface Membership Matrix (Preserving Existing Behavior + Adding `deepseek`)

| Engine | Status | REST | MCP | Deep Research | Workflows | Global (`Utils`) | Aliases |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `google` | implemented | Y | Y | Y | Y | Y | — |
| `duckduckgo` | implemented | Y | Y | Y | Y | Y | — |
| `brave` | implemented | Y | Y | Y | Y | Y | — |
| `kagi` | implemented | Y | Y | Y | Y | Y | — |
| `tavily` | implemented | Y | Y | Y | Y | Y | — |
| `serper` | implemented | Y | Y | Y | Y | Y | — |
| `searx` | implemented | Y | Y | Y | Y | Y | `searxng` |
| `exa` | implemented | Y | Y | N | Y | Y | — |
| `firecrawl` | implemented | Y | Y | N | Y | Y | — |
| `deepseek` | implemented | Y | Y | Y | Y | Y | — |
| `4chan` | implemented | Y | N | N | N | N | — |
| `baidu` | stub | Y | Y | N | Y | Y | — |
| `yandex` | stub | Y | Y | Y | Y | Y | — |
| `bing` | deprecated | Y | N | Y | Y | Y | — |
| `sogou` | stub | Y | N | N | Y | Y | — |
| `startpage` | stub | Y | N | N | Y | Y | — |
| `stract` | stub | Y | N | N | Y | Y | — |

### Preserved Symbol Contracts
- `websearch_schemas.py`: `SUPPORTED_WEBSEARCH_ENGINES = set(get_engines_for_surface("rest"))`, `WEBSEARCH_ENGINE_ALIASES = dict(SEARCH_ENGINE_ALIASES)`. Uses `normalize_search_engine_name` (keeps `searxng -> searx` and trims leading/trailing whitespace). Updates `WebSearchRequest.engine` description to include `deepseek`.
- `web_search_module.py`: `_ALLOWED_ENGINES = frozenset(get_engines_for_surface("mcp"))`. Preserves canonical-only check (no alias expansion on MCP).
- `Research/providers/config.py`: `_VALID_WEB_ENGINES = get_engines_for_surface("deep_research")`. Preserves canonical-only check.
- `Workflows/adapters/rag/_config.py`: `WebSearchConfig.engine` replaces the hardcoded `Literal[...]` with a `str` field validated by a `field_validator` using `normalize_search_engine_name` + `get_engines_for_surface("workflow")` and `json_schema_extra={"enum": list(get_workflow_schema_engine_values())}`.
- `Workflows/adapters/rag/search.py`: `valid_engines = set(get_engines_for_surface("workflow"))`, normalizing via `normalize_search_engine_name`.
- `Utils.py`: `global_search_engines = list(get_engines_for_surface("global"))`.

---

## Section 2: DeepSeek Provider, Configuration, Auth & Transport

**New provider module:** `tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py`
**Facade & dispatch:** Re-export `search_web_deepseek`, `parse_deepseek_results`, and `build_deepseek_query` in `WebSearch_APIs.py` (compatibility facade) and dispatch `"deepseek"` in `search/dispatch.py`.

### Configuration Keys
- **`tldw_Server_API/Config_Files/config.txt` (`[Search-Engines]`):**
  - `search_engine_api_key_deepseek =` *(explicitly blank — no `<placeholder>` string)*
  - `search_engine_api_url_deepseek = https://api.deepseek.com/v1/tools/search`
  - `search_engine_deepseek_need_content = False`
- **`tldw_Server_API/app/core/config.py`:**
  - Load `deepseek_search_api_key`, `deepseek_search_api_url`, and `deepseek_search_need_content` with `env.get(...) or config_parser_object.get(...)` parity and expose them under `loaded_config_data["search_engines"]`.
- **`tldw_Server_API/Config_Files/provider_key_migration.py`:**
  - Add `"search_engine_api_key_deepseek": "DEEPSEEK_SEARCH_API_KEY"`.

### Call-Time Resolution Precedence
Resolved dynamically in `search_web_deepseek` so runtime environment overrides work cleanly despite `get_loaded_config()`'s `@lru_cache(maxsize=1)`. Defensive against partial config dicts (e.g., unit tests that stub `{"search_engines": ...}` without `"deepseek_api"`).

1. **API key** (each candidate passed through `_normalize_secret`, which strips whitespace and treats empty strings and `<...>` placeholders as unset):
   1. Explicit `deepseek_api_key` argument
   2. `os.getenv("DEEPSEEK_SEARCH_API_KEY")`
   3. `os.getenv("SEARCH_ENGINE_API_KEY_DEEPSEEK")`
   4. `loaded_config.get("search_engines", {}).get("deepseek_search_api_key")`
   5. `os.getenv("DEEPSEEK_API_KEY")`
   6. `loaded_config.get("deepseek_api", {}).get("api_key")`
   - If still unset, raise `ValueError("Please provide a valid DeepSeek API key")` — treated as a **server configuration error** (not a caller `WebSearchValidationError`), logged server-side without secrets and mapped by `dispatch.py` to a safe generic `processing_error`, matching `exa.py`, `firecrawl.py`, and `serper.py`.
2. **Endpoint URL** (stripped; empty strings ignored):
   1. Explicit `deepseek_api_url` argument
   2. `os.getenv("DEEPSEEK_SEARCH_API_URL")`
   3. `os.getenv("SEARCH_ENGINE_API_URL_DEEPSEEK")`
   4. `loaded_config.get("search_engines", {}).get("deepseek_search_api_url")`
   5. Default `"https://api.deepseek.com/v1/tools/search"`
3. **`need_content`** (parsed strictly via `_parse_optional_bool` supporting `bool` and `configparser.ConfigParser.BOOLEAN_STATES` strings so `"False"` from `config.txt` never evaluates truthy; invalid non-boolean override strings raise `WebSearchValidationError`):
   1. Explicit `need_content` argument / request override / `search_params["deepseek_need_content"]`
   2. `os.getenv("DEEPSEEK_SEARCH_NEED_CONTENT")`
   3. `loaded_config.get("search_engines", {}).get("deepseek_search_need_content")`
   4. Default `False`

### Outbound Policy, Transport Bounds & Secret Redaction
- **Outbound egress precheck:** Immediately before the HTTP call, invoke `_enforce_provider_outbound_policy(deepseek_api_url, source="websearch_deepseek")` using ordinary raw-egress policy (`respect_robots=False`, no `configured_endpoint` local/private override — adhering strictly to ADR-026 and ADR-090).
- **HTTP transport:** Call `tldw_Server_API.app.core.http_client.fetch_json`:
  - `method="POST"`
  - `url=deepseek_api_url`
  - `headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}`
  - `json=payload`
  - `timeout=30.0` when `need_content=True` else `20.0`
  - `max_bytes=10 * 1024 * 1024` (10 MiB) when `need_content=True` else `2 * 1024 * 1024` (2 MiB)
- **Exception boundary hardening (`search_support.py` & `dispatch.py`):**
  - Add `tldw_Server_API.app.core.exceptions.JSONDecodeError` (`CoreJSONDecodeError`) to `_WEBSEARCH_NONCRITICAL_EXCEPTIONS` so non-JSON error responses or `max_bytes` overflows from `fetch_json` do not escape as unhandled 500s.
  - Explicitly catch `tldw_Server_API.app.core.exceptions.EgressPolicyError` in `dispatch.py` and return `{"processing_error": f"Error performing web search: Blocked by outbound policy: {e}"}` so transport/redirect-level egress denials match precheck denial semantics (including MCP's `outbound_policy_denied` mapping).
- **Log redaction (`search_support.py`):** Add `"deepseek_api_key"` and `"deepseek_search_api_key"` to `_WEBSEARCH_SENSITIVE_LOG_KEYS`.

---

## Section 3: Request Assembly, Validation, Error Handling & Result Parsing

### Typed Validation Error
Add `class WebSearchValidationError(ValueError): ...` to `search_support.py`. Because it subclasses `ValueError`, existing `except ValueError` callers stay compatible while `dispatch.py` and surface adapters can distinguish safe caller input validation errors from server/provider failures.

### Query Assembly & Fail-Fast 128-Char Limit (`build_deepseek_query`)
Pure helper exported from `search_providers/deepseek.py`:
- Collapse embedded `\r`, `\n`, and `\t` to single spaces and trim leading/trailing whitespace.
- Assemble parts in deterministic order:
  1. Base `search_query`
  2. `exact_terms`: strip outer whitespace and quotes; if non-empty, append `f'"{cleaned}"'` (avoiding double quotes)
  3. `site_whitelist`: accepts `list[str]` or comma-separated `str`; strip each domain, skip blanks, append `f"site:{domain}"`
  4. `site_blacklist`: same normalization, append `f"-site:{domain}"`
  5. `exclude_terms`: whitespace-split tokens, strip leading `-` to avoid `--term`, append `f"-{token}"`
- Join non-empty parts with a single space.
- Fail fast:
  - Empty result → raise `WebSearchValidationError("DeepSeek search query must not be empty")`
  - `len(assembled) > 128` (Unicode code points) → raise `WebSearchValidationError(f"DeepSeek search query exceeds the 128-character limit ({len(assembled)} characters)")`

### DeepSeek Payload Construction (`search_web_deepseek`)
- `query`: validated string from `build_deepseek_query(...)`.
- `count`: strict integer check (`type(result_count) is int`, rejecting `bool`) in `1..50`, else raise `WebSearchValidationError("DeepSeek result_count must be an integer between 1 and 50")`.
- `need_content`: resolved boolean (`False` by default).
- `ori_question`:
  - Explicit caller value (`ori_question` arg or `search_params["deepseek_ori_question"]`): strip whitespace/newlines; if empty or `> 128` Unicode chars, raise `WebSearchValidationError("DeepSeek ori_question must be between 1 and 128 characters")`.
  - Automatic sub-query context from `workflow.py` (`generate_and_search`, when `idx > 0` and no explicit `deepseek_ori_question` was supplied): attach via a **shallow copy** (`{**search_params, "deepseek_ori_question": ...}`) only when `1 <= len(normalized_question) <= 128`; silently omit when the original question is longer so multi-sentence questions split into short sub-queries still succeed.
- `localization`: never populated from `content_country` or `geolocation`. Included only when explicitly provided via `localization` arg or `search_params["deepseek_localization"]`, validated with `ipaddress.ip_address(value.strip())` (IPv4 or IPv6); invalid values raise `WebSearchValidationError("DeepSeek localization must be a valid IP address")`.
- Unsupported standard search filters (`content_country`, `search_lang`, `output_lang`, `date_range`, `safesearch`, `filter`, `sort_results_by`, `geolocation`) are ignored cleanly.

### Surface Boundary Validation & Error Propagation
- **`dispatch.py` (`perform_websearch`):**
  - Catch `WebSearchValidationError` before the generic fallback and return `{"processing_error": str(e), "error_type": "validation_error"}`.
  - Catch `EgressPolicyError` and return `{"processing_error": f"Error performing web search: Blocked by outbound policy: {e}"}`.
- **REST (`websearch_schemas.py`, `workflow.py` & `research.py`):**
  - Add `deepseek_need_content: Optional[bool] = Field(default=None, description="When engine=deepseek, request full webpage content in results (default: server config, false).")` to `WebSearchRequest`.
  - Add a Pydantic model validator on `WebSearchRequest`: when `self.engine == "deepseek"`, call `build_deepseek_query(search_query=self.query, site_blacklist=self.site_blacklist, exact_terms=self.exactTerms, exclude_terms=self.excludeTerms)` so oversized requests fail immediately with HTTP `422` and a clear message.
  - Forward `"deepseek_need_content": payload.deepseek_need_content` in `research.py`'s `search_params`.
  - In `workflow.py`'s `generate_and_search`: track whether observed provider errors are validation errors (`raw_results.get("error_type") == "validation_error"`); when zero results succeed and every observed error was a validation error, set `web_search_results_dict["error_type"] = "validation_error"` alongside `web_search_results_dict["error"] = observed_provider_errors[0]`.
  - In `research.py`'s `_get_phase1_fatal_error`: if `web_search_results_dict.get("error_type") == "validation_error"` with zero results, return `HTTPException(status_code=422, detail=str(error_message))` instead of `502 Websearch failed`.
- **MCP (`web_search_module.py`):**
  - In `_validate(...)`: when `engine == "deepseek"`, call `build_deepseek_query(search_query=query, site_whitelist=site_whitelist, site_blacklist=site_blacklist)` and map `WebSearchValidationError` → `WebToolError("invalid_arguments", str(exc))`.
  - In `_normalize(...)`: if `payload.get("error_type") == "validation_error"`, map to `WebToolError("invalid_arguments", str(error_text))`.
  - Keep `_ALLOWED_ARGS` unchanged (MCP keeps its bounded, provider-agnostic tool schema).
  - `web_research_module.py` delegates to `WebSearchModule`, so `web.research` gains `"deepseek"` automatically.
- **Workflows (`Workflows/adapters/rag/_config.py` & `search.py`):**
  - Add `deepseek_need_content: bool | None = Field(None, description="When engine=deepseek, request full webpage content via DeepSeek Search API (independent of local fetch_content scraping).")` to `WebSearchConfig`. In `search.py`, read `raw_need_content = _cfg("deepseek_need_content", "deepseekNeedContent")` and forward `None` when omitted (only coercing via `_as_bool` when explicitly provided) so workflow steps do not override server-wide `DEEPSEEK_SEARCH_NEED_CONTENT` / `config.txt` defaults.
  - Run `build_deepseek_query(...)` in `search.py` **after** template rendering (`{{...}}`) and optional `auto_query_rewrite`, and **before** `if is_test_mode():`, returning `{"error": "validation_error", "detail": str(exc), "query": query}` on failure (and likewise if `raw_results.get("error_type") == "validation_error"`).
  - Document that `deepseek_need_content=True` fetches content via DeepSeek's API, whereas `fetch_content=True` runs tldw's local `scrape_article` scraper (enabling both fetches pages twice).
- **Deep Research (`Research/providers/web.py`):**
  - Check `payload.get("processing_error")` before raising `"web search returned invalid results payload"` when `results` is missing/non-list, raising `ValueError(str(payload["processing_error"]))` so oversized `query + focus_area` queries surface the clear 128-character limit error.

### Result Parsing (`parse_deepseek_results`)
- If `not isinstance(deepseek_search_results, dict)`: call `_set_processing_error(web_search_results_dict, "Error processing DeepSeek results: invalid payload")` and return.
- Inspect `raw_items = deepseek_search_results.get("results")`:
  - If `raw_items is not None and not isinstance(raw_items, list)`: call `_set_processing_error(web_search_results_dict, "Error processing DeepSeek results: invalid results payload")` and return.
  - If `raw_items is None` (for example, an error-only payload where `process_web_search_results` already populated `web_search_results_dict["error"]`), leave `results` empty and set `total_results_found = 0`.
- For each `dict` item in `raw_items or []`:
  - `title = str(item.get("title") or "").strip()`
  - `url = str(item.get("url") or "").strip()`
  - `snippet_text = str(item.get("snippet") or "").strip()`
  - `summary_text = str(item.get("summary") or "").strip()`
  - `full_content = str(item.get("content") or "").strip()`
  - `primary_content = full_content or summary_text or snippet_text` (unclipped; MCP and Deep Research apply their own downstream truncation)
  - `relevance_score`: parse `item.get("rerank_score")` to `float` only when not `bool` and `math.isfinite(score)`, else `None` (raw `0.0–3.0` DeepSeek score preserved without rescaling)
  - `display_snippet = snippet_text or _truncate_text(summary_text or full_content)`
  - Normalized entry:
    ```python
    {
        "title": title,
        "url": url,
        "content": primary_content,
        "metadata": {
            "date_published": None,
            "author": None,
            "source": extract_domain(url) if url else None,
            "language": None,
            "relevance_score": relevance_score,
            "snippet": display_snippet,
            **({"summary": summary_text} if summary_text else {}),
        },
    }
    ```
- Set `web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])`.

---

## Section 4: Testing, Documentation, Compatibility Inventory & ADR

### Test Plan (All Offline / Mocked Transport)
New unit tests import from canonical internal modules (`search_providers.deepseek`, `search.registry`, `search.dispatch`) rather than introducing new legacy-wrapper imports from `WebSearch_APIs`; facade compatibility is tested inside `test_phase6_compatibility.py`.

1. **Registry tests (`tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py`):**
   - Exact membership parity for REST, MCP, Deep Research, Workflows, and `Utils.global_search_engines` (existing engines preserved + `"deepseek"` added).
   - Alias normalization (`searxng -> searx`) and surface isolation (canonical-only on MCP/Deep Research, alias-aware on REST/Workflows).
2. **DeepSeek provider & parser unit tests (`tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py` + `test_parsers_extended.py`):**
   - Precedence tests for API key (dedicated env → config → fallback `DEEPSEEK_API_KEY` → `[API] deepseek_api_key`), URL, and `need_content`.
   - Placeholder (`<...>`) guard on both search and LLM keys, `"False"` string-boolean config parsing, partial config dict safety, and missing-key server error (not `WebSearchValidationError`).
   - `build_deepseek_query` operator assembly (`site:`, `-site:`, quotes, excludes, comma-separated strings, whitespace/newline collapse) and exact 128 vs 129 Unicode character boundary checks (ASCII and multi-byte Unicode).
   - Parameter validation: `count` (`1..50`, `bool` rejected), explicit `ori_question` validation vs `generate_and_search` auto-omit >128 chars without mutating caller `search_params`, `localization` (valid IPv4/IPv6 accepted, country code/invalid IP rejected).
   - Transport/policy/security tests: outbound precheck denial, transport `EgressPolicyError`, `CoreJSONDecodeError` / `max_bytes` cap, HTTP `401` / `429` / `5xx` error handling, and log redaction confirming `deepseek_search_api_key`, `deepseek_api_key`, and `Authorization` never leak.
   - `parse_deepseek_results`: `need_content=False` (`summary`→`content`, `snippet`→`metadata.snippet`), `need_content=True` (`content`→`content`, `summary` preserved in metadata), fallback chains, finite `rerank_score` filtering (`bool`/`NaN`/`inf` rejected), and malformed non-dict / non-list `results` payloads.
3. **Hypothesis property-based tests (in `test_deepseek_provider.py`):**
   - Every string returned by `build_deepseek_query` satisfies `1 <= len(q) <= 128`, `q == q.strip()`, and contains no `\r` or `\n`.
   - `parse_deepseek_results` never raises unhandled exceptions on arbitrary JSON-like inputs and always emits either a finite `float` or `None` for `metadata["relevance_score"]`.
4. **Surface integration tests:**
   - REST (`test_websearch_engines_endpoint.py`, `test_request_schema.py`): `engine="deepseek"`, `deepseek_need_content` forwarding, and HTTP `422` for >128-char queries (direct and indirect).
   - MCP (`test_web_search_module.py`): `"deepseek"` in `web.search` tool enum, happy path, `invalid_arguments` for >128-char queries, and `outbound_policy_denied` propagation.
   - Deep Research (`test_research_provider_config.py`, `test_research_provider_adapters.py`): `"deepseek"` accepted in config and clear `processing_error` propagation when `query + focus_area` exceeds 128 chars.
   - Workflows (`test_rag_adapters.py`): `"deepseek"` + `deepseek_need_content` forwarding, and post-template/post-rewrite 128-char validation running before `is_test_mode()`.
5. **Compatibility, Inventory, Docs & Security Gates:**
   - Extend `tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py` to cover `"deepseek"` facade exports and outbound-policy checks alongside `tavily`, `exa`, and `firecrawl`.
   - Update `tldw_Server_API/app/core/Web_Scraping/README.md` (`Web Search Ownership` and `Extension Points`) to document `search/registry.py`.
   - Regenerate `Docs/Design/web_scraping_refactor_import_inventory.{json,md}` with `Helper_Scripts/web_scraping_refactor_inventory.py` and pass `tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py`.
   - Regenerate and verify OpenAPI contract artifacts (`apps/packages/api-types/openapi.fingerprint.json` and `apps/packages/api-types/paths.d.ts`) via `Helper_Scripts/export_openapi_schema.py` and pass `tldw_Server_API/tests/CI/test_openapi_contract_artifacts.py`.
   - Draft `Docs/ADR/152-canonical-backend-search-engine-registry.md`, update `Docs/ADR/README.md`, mirror both to `Docs/Published/ADR/`, and pass `tldw_Server_API/tests/Docs/test_published_onboarding_parity.py`.
   - Run Bandit touched-scope security gate (`ADR-006`) on all touched Python files.
