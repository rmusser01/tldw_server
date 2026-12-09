# DeepSeek Web Search Provider & Canonical Backend Search Engine Registry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add DeepSeek's standalone Search API (`POST https://api.deepseek.com/v1/tools/search`) as a backend web search provider across REST, MCP, Deep Research, Workflows, RAG, and `Utils`, backed by a canonical search-engine capability registry (`Web_Scraping/search/registry.py`).

**Architecture:** Extract backend search-engine metadata, aliases, and per-surface allowlists into a stdlib-only `Web_Scraping/search/registry.py` module, then implement `Web_Scraping/search_providers/deepseek.py` following the post-Phase-6 modular provider pattern (`search_support` + `search/dispatch.py` + `WebSearch_APIs.py` facade). Propagate typed caller validation errors (`WebSearchValidationError`) cleanly across REST (`422`), MCP (`invalid_arguments`), Workflows (`validation_error`), Deep Research, and `perform_websearch` without exposing server-side credential configuration state.

**Tech Stack:** Python 3.11+, FastAPI, Pydantic v2, `tldw_Server_API.app.core.http_client.fetch_json`, pytest, Hypothesis, Bandit, `backlog-py`.

**Spec:** [Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md](../specs/2026-12-09-deepseek-search-provider-design.md)

## Global Constraints

- **Backlog task:** `TASK-16146` (maintain with `PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd . ...`; never hand-edit task files or use Node `backlog` CLI).
- **Worktree & venv:** Work inside `.worktrees/deepseek-search-provider` (branch `feat/deepseek-search-provider`); run Python/pytest with `source ../../.venv/bin/activate` (or repo root `.venv/bin/activate`).
- **Import boundaries:** `Web_Scraping/search` and `Web_Scraping/search_providers` are in `NEW_INTERNAL_PACKAGES` — never import `WebSearch_APIs`, `Article_Extractor_Lib`, or `enhanced_web_scraping` inside them. New unit tests import from canonical internal modules; facade compatibility is verified in `test_phase6_compatibility.py`.
- **Outbound egress policy:** DeepSeek uses ordinary raw-egress policy (`_enforce_provider_outbound_policy(url, source="websearch_deepseek")`, `respect_robots=False`, NO private-network `configured_endpoint` exception) per ADR-026 and ADR-090.
- **API key resolution:** Dedicated search key (`deepseek_api_key` arg → `DEEPSEEK_SEARCH_API_KEY` → `SEARCH_ENGINE_API_KEY_DEEPSEEK` → `search_engines.deepseek_search_api_key`) falling back to LLM key (`DEEPSEEK_API_KEY` → `deepseek_api.api_key`). Treat blank and `<...>` placeholder strings as unset; leave `search_engine_api_key_deepseek =` blank in `config.txt`. Never log secrets; add `deepseek_api_key` and `deepseek_search_api_key` to `_WEBSEARCH_SENSITIVE_LOG_KEYS`.
- **Fail-fast validation:** Assembled DeepSeek query must be 1–128 Unicode characters (no silent truncation or operator dropping); `count` must be a strict `int` (not `bool`) in `1..50`; explicit `ori_question` must be 1–128 Unicode characters (auto-omitted by `generate_and_search` when longer); explicit `localization` must be a valid IPv4/IPv6 address (never mapped from `content_country`/`geolocation`). Missing API key raises `ValueError` (server config error, NOT `WebSearchValidationError`).
- **Response bounds & parsing:** Default `need_content=False` (strict boolean parsing so `"False"` from `config.txt` never evaluates truthy); `timeout=30.0` / `max_bytes=10 MiB` when `need_content=True` else `20.0` / `2 MiB`; primary `content = full_content or summary or snippet`; `metadata.relevance_score` is finite `float` (rejecting `bool`/`NaN`/`inf`) or `None`.
- **Out of scope:** DeepSeek Fetch API (`v1/tools/fetch`), frontend WebUI/extension (`apps/packages/ui/`), legacy `tldw_Server_API/app/core/WebSearch/Web_Search.py`, and changing unrelated engines' surface membership.
- **Required gates:** Regenerate `Docs/Design/web_scraping_refactor_import_inventory.{json,md}`, regenerate `apps/packages/api-types/openapi.fingerprint.json` (and verify `paths.d.ts`), mirror `Docs/ADR/152-canonical-backend-search-engine-registry.md` + `Docs/ADR/README.md` into `Docs/Published/ADR/`, and run Bandit touched-scope check (`ADR-006`).

---

## File Structure

| File | Action | Responsibility |
| --- | --- | --- |
| `tldw_Server_API/app/core/Web_Scraping/search/registry.py` | Create | Stdlib-only canonical search-engine capability catalog, aliases, and per-surface allowlist helpers |
| `tldw_Server_API/app/core/Web_Scraping/search_support.py` | Modify | Add `WebSearchValidationError`, `CoreJSONDecodeError` in `_WEBSEARCH_NONCRITICAL_EXCEPTIONS`, DeepSeek secret log-redaction keys |
| `tldw_Server_API/app/core/config.py` | Modify | Load `deepseek_search_api_key`, `deepseek_search_api_url`, `deepseek_search_need_content` with `env > config.txt` parity |
| `tldw_Server_API/Config_Files/config.txt` | Modify | Add `[Search-Engines]` entries for DeepSeek (blank key, default URL, `False` need_content) |
| `tldw_Server_API/Config_Files/provider_key_migration.py` | Modify | Map `search_engine_api_key_deepseek` -> `DEEPSEEK_SEARCH_API_KEY` |
| `tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py` | Create | `build_deepseek_query`, `search_web_deepseek`, `parse_deepseek_results`, key/URL/bool resolution, outbound policy & bounded `fetch_json` |
| `tldw_Server_API/app/core/Web_Scraping/search/dispatch.py` | Modify | Dispatch/parse `"deepseek"`, propagate `WebSearchValidationError` (`error_type="validation_error"`) and `EgressPolicyError` |
| `tldw_Server_API/app/core/Web_Scraping/search/workflow.py` | Modify | Attach auto `deepseek_ori_question` on shallow copy for sub-queries (`idx > 0`), propagate `error_type="validation_error"` on all-validation failure |
| `tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py` | Modify | Re-export `search_web_deepseek`, `parse_deepseek_results`, `build_deepseek_query` |
| `tldw_Server_API/app/core/Utils/Utils.py` | Modify | Derive `global_search_engines` from `search/registry.py` |
| `tldw_Server_API/app/api/v1/schemas/websearch_schemas.py` | Modify | Derive REST engine set/aliases from `registry.py`, add `deepseek_need_content`, model validator for DeepSeek query |
| `tldw_Server_API/app/api/v1/endpoints/research.py` | Modify | Forward `deepseek_need_content`, map `error_type=="validation_error"` in `_get_phase1_fatal_error` to HTTP `422` |
| `tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py` | Modify | Derive `_ALLOWED_ENGINES` from `registry.py`, validate DeepSeek query in `_validate` & `validation_error` in `_normalize` |
| `tldw_Server_API/app/core/Research/providers/config.py` | Modify | Derive `_VALID_WEB_ENGINES` from `registry.py` |
| `tldw_Server_API/app/core/Research/providers/web.py` | Modify | Surface `payload.get("processing_error")` before raising generic invalid-results error |
| `tldw_Server_API/app/core/Workflows/adapters/rag/_config.py` | Modify | Validate `WebSearchConfig.engine` via `registry.py`, add `deepseek_need_content: bool \| None` |
| `tldw_Server_API/app/core/Workflows/adapters/rag/search.py` | Modify | Use `registry.py`, forward `deepseek_need_content` without clobbering `None`, validate DeepSeek query after render/rewrite & before `is_test_mode()` |
| `tldw_Server_API/app/core/Web_Scraping/README.md` | Modify | Document `search/registry.py` in Web Search Ownership and Extension Points |
| `Docs/ADR/152-canonical-backend-search-engine-registry.md` + `Docs/ADR/README.md` + `Docs/Published/ADR/` | Create/Modify | Record ADR-152 and mirror to Published ADRs |
| `Docs/Design/web_scraping_refactor_import_inventory.{json,md}` | Regenerate | Refresh compatibility import inventory |
| `apps/packages/api-types/openapi.fingerprint.json` | Regenerate | Refresh OpenAPI schema fingerprint after `WebSearchRequest` update |
| Tests (`test_search_engine_registry.py`, `test_deepseek_provider.py`, `test_parsers_extended.py`, `test_phase6_compatibility.py`, `test_request_schema.py`, `test_websearch_engines_endpoint.py`, `test_web_search_module.py`, `test_research_provider_config.py`, `test_research_provider_adapters.py`, `test_rag_adapters.py`) | Create/Modify | Unit, Hypothesis property-based, integration, compatibility, and contract tests |

---

### Task 1: Canonical Backend Search Engine Registry & Surface Allowlists

**Files:**
- Create: `tldw_Server_API/app/core/Web_Scraping/search/registry.py`
- Modify: `tldw_Server_API/app/core/Utils/Utils.py:218-235`
- Modify: `tldw_Server_API/app/api/v1/schemas/websearch_schemas.py:11-46,92-101`
- Modify: `tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py:39-56`
- Modify: `tldw_Server_API/app/core/Research/providers/config.py:13-24`
- Modify: `tldw_Server_API/app/core/Workflows/adapters/rag/_config.py:1-51`
- Modify: `tldw_Server_API/app/core/Workflows/adapters/rag/search.py:283-319`
- Test: `tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py`

**Interfaces:**
- Consumes: Python stdlib only (`dataclasses`, `types.MappingProxyType`, `typing`).
- Produces (`tldw_Server_API.app.core.Web_Scraping.search.registry`):
  - `SearchEngineSpec` (frozen dataclass with `name`, `aliases`, `status`, `rest_allowed`, `mcp_allowed`, `deep_research_allowed`, `workflow_allowed`, `global_catalog`)
  - `SEARCH_ENGINE_REGISTRY: Mapping[str, SearchEngineSpec]`
  - `SEARCH_ENGINE_ALIASES: Mapping[str, str]`
  - `normalize_search_engine_name(value: str) -> str`
  - `get_engines_for_surface(surface: Literal["rest", "mcp", "deep_research", "workflow", "global"]) -> tuple[str, ...]`
  - `get_workflow_schema_engine_values() -> tuple[str, ...]`

- [ ] **Step 1: Write the failing registry and surface-parity tests**

Create `tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py`:

```python
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_registry_surface_allowlists_preserve_existing_sets_and_include_deepseek() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search.registry import (
        SEARCH_ENGINE_ALIASES,
        SEARCH_ENGINE_REGISTRY,
        get_engines_for_surface,
        get_workflow_schema_engine_values,
        normalize_search_engine_name,
    )

    assert "deepseek" in SEARCH_ENGINE_REGISTRY
    assert SEARCH_ENGINE_REGISTRY["deepseek"].status == "implemented"
    assert SEARCH_ENGINE_ALIASES == {"searxng": "searx"}
    assert normalize_search_engine_name("  SEARXNG ") == "searx"
    assert normalize_search_engine_name(" DeepSeek ") == "deepseek"

    assert set(get_engines_for_surface("rest")) == {
        "google", "duckduckgo", "brave", "kagi", "tavily", "searx",
        "exa", "firecrawl", "deepseek", "baidu", "bing", "yandex",
        "sogou", "startpage", "stract", "serper", "4chan",
    }
    assert set(get_engines_for_surface("mcp")) == {
        "google", "duckduckgo", "brave", "kagi", "serper", "tavily",
        "exa", "firecrawl", "deepseek", "searx", "yandex", "baidu",
    }
    assert set(get_engines_for_surface("deep_research")) == {
        "duckduckgo", "brave", "google", "kagi", "serper", "tavily",
        "searx", "bing", "yandex", "deepseek",
    }
    assert set(get_engines_for_surface("workflow")) == {
        "google", "duckduckgo", "brave", "kagi", "tavily", "searx",
        "exa", "firecrawl", "deepseek", "baidu", "bing", "yandex",
        "sogou", "startpage", "stract", "serper",
    }
    assert set(get_engines_for_surface("global")) == set(get_engines_for_surface("workflow"))
    assert "searxng" in get_workflow_schema_engine_values()
    assert "deepseek" in get_workflow_schema_engine_values()


def test_all_backend_surfaces_derive_from_canonical_registry() -> None:
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import (
        SUPPORTED_WEBSEARCH_ENGINES,
        WEBSEARCH_ENGINE_ALIASES,
    )
    from tldw_Server_API.app.core.MCP_unified.modules.implementations.web_search_module import (
        _ALLOWED_ENGINES,
    )
    from tldw_Server_API.app.core.Research.providers.config import _VALID_WEB_ENGINES
    from tldw_Server_API.app.core.Utils.Utils import global_search_engines
    from tldw_Server_API.app.core.Web_Scraping.search.registry import (
        SEARCH_ENGINE_ALIASES,
        get_engines_for_surface,
    )
    from tldw_Server_API.app.core.Workflows.adapters.rag._config import WebSearchConfig

    assert SUPPORTED_WEBSEARCH_ENGINES == set(get_engines_for_surface("rest"))
    assert WEBSEARCH_ENGINE_ALIASES == dict(SEARCH_ENGINE_ALIASES)
    assert _ALLOWED_ENGINES == frozenset(get_engines_for_surface("mcp"))
    assert set(_VALID_WEB_ENGINES) == set(get_engines_for_surface("deep_research"))
    assert set(global_search_engines) == set(get_engines_for_surface("global"))

    cfg = WebSearchConfig(query="hello", engine="deepseek")
    assert cfg.engine == "deepseek"
    alias_cfg = WebSearchConfig(query="hello", engine="searxng")
    assert alias_cfg.engine == "searx"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ../../.venv/bin/activate && python -m pytest tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_Server_API.app.core.Web_Scraping.search.registry'`.

- [ ] **Step 3: Create `tldw_Server_API/app/core/Web_Scraping/search/registry.py`**

```python
"""Canonical backend search-engine capability catalog and surface allowlists.

This module intentionally uses only Python standard-library imports so higher
layers (Utils, REST schemas, MCP, Deep Research, Workflows, and dispatch) can
import it without circular dependencies or startup configuration I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

SearchEngineStatus = Literal["implemented", "stub", "deprecated"]
SearchEngineSurface = Literal["rest", "mcp", "deep_research", "workflow", "global"]


@dataclass(frozen=True, slots=True)
class SearchEngineSpec:
    """Declarative capability metadata for one backend web-search engine."""

    name: str
    aliases: tuple[str, ...] = ()
    status: SearchEngineStatus = "implemented"
    rest_allowed: bool = True
    mcp_allowed: bool = False
    deep_research_allowed: bool = False
    workflow_allowed: bool = True
    global_catalog: bool = True


_ENGINE_SPECS: tuple[SearchEngineSpec, ...] = (
    SearchEngineSpec(
        name="baidu",
        status="stub",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="bing",
        status="deprecated",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="brave",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="deepseek",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="duckduckgo",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="exa",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="firecrawl",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="google",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="kagi",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="searx",
        aliases=("searxng",),
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="serper",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="tavily",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="yandex",
        status="stub",
        rest_allowed=True,
        mcp_allowed=True,
        deep_research_allowed=True,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="sogou",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="startpage",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="stract",
        status="stub",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=True,
        global_catalog=True,
    ),
    SearchEngineSpec(
        name="4chan",
        status="implemented",
        rest_allowed=True,
        mcp_allowed=False,
        deep_research_allowed=False,
        workflow_allowed=False,
        global_catalog=False,
    ),
)

SEARCH_ENGINE_REGISTRY: Mapping[str, SearchEngineSpec] = MappingProxyType(
    {spec.name: spec for spec in _ENGINE_SPECS}
)

SEARCH_ENGINE_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        alias: spec.name
        for spec in _ENGINE_SPECS
        for alias in spec.aliases
    }
)

_SURFACE_ATTRS: Mapping[SearchEngineSurface, str] = MappingProxyType(
    {
        "rest": "rest_allowed",
        "mcp": "mcp_allowed",
        "deep_research": "deep_research_allowed",
        "workflow": "workflow_allowed",
        "global": "global_catalog",
    }
)


def normalize_search_engine_name(value: str) -> str:
    """Normalize whitespace/case and resolve configured search-engine aliases."""
    normalized = str(value).strip().lower()
    return SEARCH_ENGINE_ALIASES.get(normalized, normalized)


def get_engines_for_surface(surface: SearchEngineSurface) -> tuple[str, ...]:
    """Return canonical engine names enabled for the requested backend surface."""
    attr = _SURFACE_ATTRS.get(surface)
    if attr is None:
        raise ValueError(f"Unknown search engine surface: {surface!r}")
    return tuple(spec.name for spec in _ENGINE_SPECS if getattr(spec, attr))


def get_workflow_schema_engine_values() -> tuple[str, ...]:
    """Return canonical workflow engines plus their aliases for schema enum metadata."""
    values: list[str] = []
    for spec in _ENGINE_SPECS:
        if not spec.workflow_allowed:
            continue
        values.append(spec.name)
        values.extend(spec.aliases)
    return tuple(values)


__all__ = [
    "SEARCH_ENGINE_ALIASES",
    "SEARCH_ENGINE_REGISTRY",
    "SearchEngineSpec",
    "SearchEngineStatus",
    "SearchEngineSurface",
    "get_engines_for_surface",
    "get_workflow_schema_engine_values",
    "normalize_search_engine_name",
]
```

- [ ] **Step 4: Wire all six backend allowlists to `search/registry.py`**

1. In `tldw_Server_API/app/core/Utils/Utils.py:218-235`:
```python
from tldw_Server_API.app.core.Web_Scraping.search.registry import get_engines_for_surface

global_search_engines = list(get_engines_for_surface("global"))
```

2. In `tldw_Server_API/app/api/v1/schemas/websearch_schemas.py:11-46,92-101`:
```python
from tldw_Server_API.app.core.Web_Scraping.search.registry import (
    SEARCH_ENGINE_ALIASES,
    get_engines_for_surface,
    normalize_search_engine_name,
)

# Expose engines that are implemented or explicitly stubbed server-side.
# Deprecated/placeholder engines return a processing_error rather than 422.
SUPPORTED_WEBSEARCH_ENGINES = set(get_engines_for_surface("rest"))

WEBSEARCH_ENGINE_ALIASES = dict(SEARCH_ENGINE_ALIASES)
```
Update `WebSearchRequest.engine` description to include `deepseek`:
```python
    engine: str = Field(
        "google",
        description=(
            "Search engine to use. Supported: google, duckduckgo, brave, kagi, tavily, "
            "searx (alias: searxng), serper, exa, firecrawl, deepseek, 4chan"
        ),
    )
```
Update `validate_engine`:
```python
    @field_validator("engine")
    @classmethod
    def validate_engine(cls, value: str) -> str:
        engine = normalize_search_engine_name(value)
        if engine not in SUPPORTED_WEBSEARCH_ENGINES:
            allowed = ", ".join(sorted(SUPPORTED_WEBSEARCH_ENGINES))
            raise ValueError(f"Unsupported engine '{value}'. Supported engines: {allowed}")
        return engine
```

3. In `tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py:39-56`:
```python
from tldw_Server_API.app.core.Web_Scraping.search.registry import get_engines_for_surface

# Curated provider allow-list. Mirrors the engines dispatched by
# ``WebSearch_APIs.perform_websearch`` that return normalized results.
_ALLOWED_ENGINES = frozenset(get_engines_for_surface("mcp"))
```

4. In `tldw_Server_API/app/core/Research/providers/config.py:13-24`:
```python
from tldw_Server_API.app.core.Web_Scraping.search.registry import get_engines_for_surface

_VALID_WEB_ENGINES = get_engines_for_surface("deep_research")
```

5. In `tldw_Server_API/app/core/Workflows/adapters/rag/_config.py:1-51`:
Import `field_validator` from `pydantic` and import `get_engines_for_surface`, `get_workflow_schema_engine_values`, `normalize_search_engine_name` from `tldw_Server_API.app.core.Web_Scraping.search.registry`. Replace `WebSearchConfig.engine`'s `Literal[...]` with:
```python
_WORKFLOW_WEBSEARCH_ENGINES = frozenset(get_engines_for_surface("workflow"))
```
and inside `WebSearchConfig`:
```python
    engine: str = Field(
        "google",
        description="Search engine/provider",
        json_schema_extra={"enum": list(get_workflow_schema_engine_values())},
    )

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        normalized = normalize_search_engine_name(value)
        if normalized not in _WORKFLOW_WEBSEARCH_ENGINES:
            allowed = ", ".join(sorted(_WORKFLOW_WEBSEARCH_ENGINES))
            raise ValueError(f"Unsupported engine '{value}'. Supported engines: {allowed}")
        return normalized
```

6. In `tldw_Server_API/app/core/Workflows/adapters/rag/search.py:283-319`:
Import `get_engines_for_surface`, `normalize_search_engine_name` from `tldw_Server_API.app.core.Web_Scraping.search.registry`, normalize `engine = normalize_search_engine_name(str(_cfg("engine", "provider", "search_engine", default="google")))`, and set `valid_engines = set(get_engines_for_surface("workflow"))`.

- [ ] **Step 5: Run tests to verify they pass**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py \
  tldw_Server_API/tests/WebSearch/unit/test_request_schema.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py \
  tldw_Server_API/tests/Research/test_research_provider_config.py \
  tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py
```
Expected: All PASS.

- [ ] **Step 6: Commit**

```bash
git add \
  tldw_Server_API/app/core/Web_Scraping/search/registry.py \
  tldw_Server_API/app/core/Utils/Utils.py \
  tldw_Server_API/app/api/v1/schemas/websearch_schemas.py \
  tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py \
  tldw_Server_API/app/core/Research/providers/config.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/_config.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/search.py \
  tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py
git commit -m "feat(websearch): add canonical backend search engine registry (TASK-16146)"
```

---

### Task 2: Shared Validation/Transport Exceptions, Config Keys & Secret Redaction

**Files:**
- Modify: `tldw_Server_API/app/core/Web_Scraping/search_support.py:12-46,119-137`
- Modify: `tldw_Server_API/app/core/config.py:4810-4820,5604-5615`
- Modify: `tldw_Server_API/Config_Files/config.txt:1557-1563`
- Modify: `tldw_Server_API/Config_Files/provider_key_migration.py:35-48`
- Test: `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py` (initial support/config tests)

**Interfaces:**
- Consumes: `tldw_Server_API.app.core.exceptions.JSONDecodeError as CoreJSONDecodeError`.
- Produces:
  - `tldw_Server_API.app.core.Web_Scraping.search_support.WebSearchValidationError(ValueError)`
  - `CoreJSONDecodeError` included in `search_support._WEBSEARCH_NONCRITICAL_EXCEPTIONS`
  - `"deepseek_api_key"` and `"deepseek_search_api_key"` in `search_support._WEBSEARCH_SENSITIVE_LOG_KEYS`
  - `loaded_config["search_engines"]["deepseek_search_api_key"]`, `["deepseek_search_api_url"]`, `["deepseek_search_need_content"]`

- [ ] **Step 1: Write failing tests for support exception, redaction, and config loading**

Create `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py`:

```python
from __future__ import annotations

import configparser
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_search_support_exports_validation_error_and_redacts_deepseek_keys() -> None:
    from tldw_Server_API.app.core.exceptions import JSONDecodeError as CoreJSONDecodeError
    from tldw_Server_API.app.core.Web_Scraping.search_support import (
        _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
        WebSearchValidationError,
        _redact_websearch_log_value,
    )

    err = WebSearchValidationError("query too long")
    assert isinstance(err, ValueError)
    assert CoreJSONDecodeError in _WEBSEARCH_NONCRITICAL_EXCEPTIONS

    redacted = _redact_websearch_log_value(
        {
            "deepseek_api_key": "sk-secret-llm",
            "deepseek_search_api_key": "sk-secret-search",
            "Authorization": "Bearer sk-secret-header",
            "query": "deepseek_search_api_key=sk-secret-inline",
        }
    )
    assert redacted["deepseek_api_key"] == "[REDACTED]"
    assert redacted["deepseek_search_api_key"] == "[REDACTED]"
    assert redacted["Authorization"] == "[REDACTED]"
    assert "sk-secret-inline" not in redacted["query"]


def test_config_txt_leaves_deepseek_search_key_blank_and_defaults_need_content_false() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    cfg_path = repo_root / "tldw_Server_API" / "Config_Files" / "config.txt"
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(cfg_path, encoding="utf-8")

    assert parser.get("Search-Engines", "search_engine_api_key_deepseek") == ""
    assert parser.get("Search-Engines", "search_engine_api_url_deepseek") == (
        "https://api.deepseek.com/v1/tools/search"
    )
    assert parser.get("Search-Engines", "search_engine_deepseek_need_content").lower() == "false"


def test_provider_key_migration_maps_deepseek_search_key() -> None:
    from tldw_Server_API.Config_Files.provider_key_migration import _SEARCH

    assert _SEARCH["search_engine_api_key_deepseek"] == "DEEPSEEK_SEARCH_API_KEY"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ../../.venv/bin/activate && python -m pytest tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py -v`
Expected: FAIL with `ImportError: cannot import name 'WebSearchValidationError'`.

- [ ] **Step 3: Implement `search_support.py`, `config.py`, `config.txt`, and `provider_key_migration.py` changes**

1. In `tldw_Server_API/app/core/Web_Scraping/search_support.py`:
   - Import `JSONDecodeError as CoreJSONDecodeError` alongside `NetworkError, RetryExhaustedError` from `tldw_Server_API.app.core.exceptions`.
   - Define `class WebSearchValidationError(ValueError): """Safe caller-facing validation failure for web search parameters."""`.
   - Add `CoreJSONDecodeError` to `_WEBSEARCH_NONCRITICAL_EXCEPTIONS`.
   - Add `"deepseek_api_key"` and `"deepseek_search_api_key"` to `_WEBSEARCH_SENSITIVE_LOG_KEYS`.

2. In `tldw_Server_API/Config_Files/config.txt` under `[Search-Engines]` (immediately after `search_engine_api_url_firecrawl`):
```ini
search_engine_api_key_deepseek =
search_engine_api_url_deepseek = https://api.deepseek.com/v1/tools/search
search_engine_deepseek_need_content = False
```

3. In `tldw_Server_API/app/core/config.py`:
   - Near line 4813 (immediately after Firecrawl Search Settings):
```python
        # DeepSeek Search Settings
        deepseek_search_api_key = (
            env.get('DEEPSEEK_SEARCH_API_KEY')
            or env.get('SEARCH_ENGINE_API_KEY_DEEPSEEK')
            or config_parser_object.get('Search-Engines', 'search_engine_api_key_deepseek', fallback='')
        )
        deepseek_search_api_url = (
            env.get('DEEPSEEK_SEARCH_API_URL')
            or env.get('SEARCH_ENGINE_API_URL_DEEPSEEK')
            or config_parser_object.get(
                'Search-Engines',
                'search_engine_api_url_deepseek',
                fallback='https://api.deepseek.com/v1/tools/search',
            )
        )
        deepseek_search_need_content = (
            env.get('DEEPSEEK_SEARCH_NEED_CONTENT')
            or config_parser_object.get('Search-Engines', 'search_engine_deepseek_need_content', fallback='False')
        )
```
   - In `'search_engines': { ... }` (near line 5608):
```python
                'deepseek_search_api_key': deepseek_search_api_key,
                'deepseek_search_api_url': deepseek_search_api_url,
                'deepseek_search_need_content': deepseek_search_need_content,
```

4. In `tldw_Server_API/Config_Files/provider_key_migration.py:35-47`, add `"search_engine_api_key_deepseek": "DEEPSEEK_SEARCH_API_KEY",` inside `_SEARCH`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `source ../../.venv/bin/activate && python -m pytest tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py -v`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add \
  tldw_Server_API/app/core/Web_Scraping/search_support.py \
  tldw_Server_API/app/core/config.py \
  tldw_Server_API/Config_Files/config.txt \
  tldw_Server_API/Config_Files/provider_key_migration.py \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py
git commit -m "feat(websearch): add DeepSeek search config, validation error, and redaction (TASK-16146)"
```

---

### Task 3: DeepSeek Search Provider & Parser (`search_providers/deepseek.py`) + Unit & Hypothesis Tests

**Files:**
- Create: `tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py`
- Modify: `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py`
- Modify: `tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py`

**Interfaces:**
- Consumes: `search_support` (`WebSearchValidationError`, `_WEBSEARCH_NONCRITICAL_EXCEPTIONS`, `_enforce_provider_outbound_policy`, `_set_processing_error`, `_truncate_text`, `extract_domain`, `get_loaded_config`), `tldw_Server_API.app.core.http_client.fetch_json`.
- Produces (`tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek`):
  - `DEEPSEEK_MAX_QUERY_CHARS = 128`
  - `DEEPSEEK_DEFAULT_API_URL = "https://api.deepseek.com/v1/tools/search"`
  - `build_deepseek_query(*, search_query: str, site_whitelist: list[str] | str | None = None, site_blacklist: list[str] | str | None = None, exact_terms: str | None = None, exclude_terms: str | None = None) -> str`
  - `search_web_deepseek(search_query: str, result_count: int = 10, site_whitelist: list[str] | str | None = None, site_blacklist: list[str] | str | None = None, exactTerms: str | None = None, excludeTerms: str | None = None, need_content: bool | str | None = None, ori_question: str | None = None, localization: str | None = None, deepseek_api_key: str | None = None, deepseek_api_url: str | None = None) -> dict[str, Any]`
  - `parse_deepseek_results(deepseek_search_results: Any, web_search_results_dict: dict[str, Any]) -> None`

- [ ] **Step 1: Append comprehensive failing provider, parser, security, and Hypothesis property tests**

Append to `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py`:

```python
import math
from unittest.mock import Mock

from hypothesis import given, settings, strategies as st


def test_build_deepseek_query_assembles_operators_and_enforces_128_unicode_chars() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        build_deepseek_query,
    )
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    assembled = build_deepseek_query(
        search_query="  python\nasyncio\tguide ",
        exact_terms='"event loop"',
        site_whitelist="docs.python.org, peps.python.org",
        site_blacklist=["spam.example"],
        exclude_terms="-legacy deprecated",
    )
    assert assembled == (
        'python asyncio guide "event loop" site:docs.python.org site:peps.python.org '
        "-site:spam.example -legacy -deprecated"
    )

    exact_128 = "é" * 128
    assert build_deepseek_query(search_query=exact_128) == exact_128

    with pytest.raises(WebSearchValidationError, match="128-character limit"):
        build_deepseek_query(search_query="é" * 129)

    with pytest.raises(WebSearchValidationError, match="must not be empty"):
        build_deepseek_query(search_query="   \n\t ")


def test_search_web_deepseek_key_url_and_need_content_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds

    for env_key in (
        "DEEPSEEK_SEARCH_API_KEY",
        "SEARCH_ENGINE_API_KEY_DEEPSEEK",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_SEARCH_API_URL",
        "SEARCH_ENGINE_API_URL_DEEPSEEK",
        "DEEPSEEK_SEARCH_NEED_CONTENT",
    ):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    monkeypatch.setattr(
        ds,
        "get_loaded_config",
        lambda: {
            "search_engines": {
                "deepseek_search_api_key": "<deepseek_api_key>",
                "deepseek_search_need_content": "False",
            },
            "deepseek_api": {"api_key": "sk-llm-fallback"},
        },
    )

    fetch = Mock(return_value={"results": []})
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    ds.search_web_deepseek("hello world", result_count=5)
    kwargs = fetch.call_args.kwargs
    assert kwargs["url"] == "https://api.deepseek.com/v1/tools/search"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-llm-fallback"
    assert kwargs["json"] == {"query": "hello world", "count": 5, "need_content": False}
    assert kwargs["timeout"] == 20.0
    assert kwargs["max_bytes"] == 2 * 1024 * 1024

    # Dedicated env key overrides fallback; need_content=True raises timeout & max_bytes
    monkeypatch.setenv("DEEPSEEK_SEARCH_API_KEY", "sk-search-env")
    monkeypatch.setenv("DEEPSEEK_SEARCH_NEED_CONTENT", "true")
    fetch.reset_mock()
    ds.search_web_deepseek("hello world", result_count=3)
    kwargs = fetch.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sk-search-env"
    assert kwargs["json"]["need_content"] is True
    assert kwargs["timeout"] == 30.0
    assert kwargs["max_bytes"] == 10 * 1024 * 1024


def test_search_web_deepseek_missing_key_raises_plain_value_error_not_validation_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    for env_key in ("DEEPSEEK_SEARCH_API_KEY", "SEARCH_ENGINE_API_KEY_DEEPSEEK", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setattr(ds, "get_loaded_config", lambda: {"search_engines": {}})

    with pytest.raises(ValueError, match="DeepSeek API key") as exc_info:
        ds.search_web_deepseek("hello")
    assert not isinstance(exc_info.value, WebSearchValidationError)


def test_search_web_deepseek_validates_count_ori_question_and_localization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Web_Scraping.search_providers import deepseek as ds
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    monkeypatch.setattr(ds, "_enforce_provider_outbound_policy", lambda url, **kwargs: None)
    fetch = Mock(return_value={"results": []})
    monkeypatch.setattr(http_client, "fetch_json", fetch)

    with pytest.raises(WebSearchValidationError, match="between 1 and 50"):
        ds.search_web_deepseek("ok", result_count=True, deepseek_api_key="sk-test")  # type: ignore[arg-type]
    with pytest.raises(WebSearchValidationError, match="between 1 and 50"):
        ds.search_web_deepseek("ok", result_count=51, deepseek_api_key="sk-test")
    with pytest.raises(WebSearchValidationError, match="ori_question"):
        ds.search_web_deepseek("ok", ori_question="x" * 129, deepseek_api_key="sk-test")
    with pytest.raises(WebSearchValidationError, match="IP address"):
        ds.search_web_deepseek("ok", localization="US", deepseek_api_key="sk-test")

    ds.search_web_deepseek(
        "ok",
        result_count=4,
        ori_question="What is ok?",
        localization="2001:db8::1",
        deepseek_api_key="sk-test",
    )
    assert fetch.call_args.kwargs["json"] == {
        "query": "ok",
        "count": 4,
        "need_content": False,
        "ori_question": "What is ok?",
        "localization": "2001:db8::1",
    }


def test_parse_deepseek_results_maps_summary_snippet_content_and_scores() -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    raw = {
        "results": [
            {
                "title": "DeepSeek Docs",
                "url": "https://api-docs.deepseek.com/guides/search",
                "snippet": "Short UI snippet",
                "summary": "Longer LLM summary text",
                "content": "",
                "rerank_score": 2.75,
            },
            {
                "title": "Full Content Page",
                "url": "https://example.org/page",
                "snippet": "Brief snippet",
                "summary": "Medium summary",
                "content": "# Full Markdown Content",
                "rerank_score": float("nan"),
            },
        ]
    }
    out: dict = {"results": []}
    parse_deepseek_results(raw, out)
    assert out["total_results_found"] == 2
    assert out["results"][0]["content"] == "Longer LLM summary text"
    assert out["results"][0]["metadata"]["snippet"] == "Short UI snippet"
    assert out["results"][0]["metadata"]["relevance_score"] == 2.75
    assert out["results"][0]["metadata"]["source"] == "api-docs.deepseek.com"
    assert out["results"][1]["content"] == "# Full Markdown Content"
    assert out["results"][1]["metadata"]["summary"] == "Medium summary"
    assert out["results"][1]["metadata"]["relevance_score"] is None

    malformed_out: dict = {"results": []}
    parse_deepseek_results({"results": "not-a-list"}, malformed_out)
    assert malformed_out["processing_error"] is not None


@settings(max_examples=50, deadline=None)
@given(
    query=st.text(max_size=160),
    exact=st.one_of(st.none(), st.text(max_size=40)),
    exclude=st.one_of(st.none(), st.text(max_size=40)),
)
def test_hypothesis_build_deepseek_query_invariants(
    query: str, exact: str | None, exclude: str | None
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        build_deepseek_query,
    )
    from tldw_Server_API.app.core.Web_Scraping.search_support import WebSearchValidationError

    try:
        built = build_deepseek_query(
            search_query=query, exact_terms=exact, exclude_terms=exclude
        )
    except WebSearchValidationError:
        return
    assert 1 <= len(built) <= 128
    assert built == built.strip()
    assert "\r" not in built and "\n" not in built


@settings(max_examples=50, deadline=None)
@given(
    payload=st.one_of(
        st.none(),
        st.text(),
        st.integers(),
        st.dictionaries(
            st.text(max_size=20),
            st.one_of(
                st.none(),
                st.text(max_size=40),
                st.lists(
                    st.one_of(
                        st.none(),
                        st.text(max_size=20),
                        st.dictionaries(
                            st.sampled_from(["title", "url", "snippet", "summary", "content", "rerank_score"]),
                            st.one_of(st.none(), st.text(max_size=40), st.floats(), st.booleans()),
                        ),
                    ),
                    max_size=5,
                ),
            ),
            max_size=5,
        ),
    )
)
def test_hypothesis_parse_deepseek_results_never_crashes(payload: object) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    out: dict = {"results": []}
    parse_deepseek_results(payload, out)
    for item in out.get("results", []):
        score = item["metadata"]["relevance_score"]
        assert score is None or (isinstance(score, float) and math.isfinite(score))
```

Also append this parser test to `tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py`:

```python
def test_parse_deepseek_results_maps_fields():
    from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
        parse_deepseek_results,
    )

    raw = {
        "results": [
            {
                "title": "DeepSeek Search",
                "url": "https://api-docs.deepseek.com/guides/search",
                "snippet": "Short snippet",
                "summary": "Detailed summary for RAG",
                "content": "",
                "rerank_score": 2.4,
            }
        ]
    }
    out = {"results": []}
    parse_deepseek_results(raw, out)
    assert out["total_results_found"] == 1
    r = out["results"][0]
    assert r["title"] == "DeepSeek Search"
    assert r["url"] == "https://api-docs.deepseek.com/guides/search"
    assert r["content"] == "Detailed summary for RAG"
    assert r["metadata"]["snippet"] == "Short snippet"
    assert r["metadata"]["relevance_score"] == 2.4
    assert r["metadata"]["source"] == "api-docs.deepseek.com"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `source ../../.venv/bin/activate && python -m pytest tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek'`.

- [ ] **Step 3: Create `tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py`**

```python
"""DeepSeek Search API adapter and result parser.

Official Search API: POST https://api.deepseek.com/v1/tools/search
"""

from __future__ import annotations

import configparser
import ipaddress
import math
import os
import re
from typing import Any

from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    WebSearchValidationError,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    _truncate_text,
    extract_domain,
    get_loaded_config,
)

DEEPSEEK_DEFAULT_API_URL = "https://api.deepseek.com/v1/tools/search"
DEEPSEEK_MAX_QUERY_CHARS = 128
DEEPSEEK_MAX_COUNT = 50
DEEPSEEK_MIN_COUNT = 1
DEEPSEEK_DEFAULT_TIMEOUT_S = 20.0
DEEPSEEK_CONTENT_TIMEOUT_S = 30.0
DEEPSEEK_DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEEPSEEK_CONTENT_MAX_BYTES = 10 * 1024 * 1024

_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return _CONTROL_WS_RE.sub(" ", str(value)).strip()


def _normalize_secret(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.startswith("<") and stripped.endswith(">") and len(stripped) >= 3:
        return None
    return stripped


def _normalize_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _parse_optional_bool(value: Any, *, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned in configparser.ConfigParser.BOOLEAN_STATES:
            return configparser.ConfigParser.BOOLEAN_STATES[cleaned]
    raise WebSearchValidationError(f"DeepSeek {field_name} must be a boolean")


def _as_domain_list(value: list[str] | str | None) -> list[str]:
    if value is None:
        return []
    raw_items: list[str]
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, list):
        raw_items = [str(item) for item in value]
    else:
        return []
    domains: list[str] = []
    for item in raw_items:
        cleaned = _clean_text(item)
        if cleaned:
            domains.append(cleaned)
    return domains


def build_deepseek_query(
    *,
    search_query: str,
    site_whitelist: list[str] | str | None = None,
    site_blacklist: list[str] | str | None = None,
    exact_terms: str | None = None,
    exclude_terms: str | None = None,
) -> str:
    """Assemble and validate a DeepSeek Search query (1..128 Unicode characters)."""
    parts: list[str] = []

    base_query = _clean_text(search_query)
    if base_query:
        parts.append(base_query)

    exact_cleaned = _clean_text(exact_terms).strip('"').strip()
    if exact_cleaned:
        parts.append(f'"{exact_cleaned}"')

    for domain in _as_domain_list(site_whitelist):
        parts.append(f"site:{domain}")
    for domain in _as_domain_list(site_blacklist):
        parts.append(f"-site:{domain}")

    exclude_cleaned = _clean_text(exclude_terms)
    if exclude_cleaned:
        for token in exclude_cleaned.split():
            cleaned_token = token.lstrip("-").strip()
            if cleaned_token:
                parts.append(f"-{cleaned_token}")

    assembled = " ".join(parts).strip()
    if not assembled:
        raise WebSearchValidationError("DeepSeek search query must not be empty")
    if len(assembled) > DEEPSEEK_MAX_QUERY_CHARS:
        raise WebSearchValidationError(
            f"DeepSeek search query exceeds the {DEEPSEEK_MAX_QUERY_CHARS}-character limit "
            f"({len(assembled)} characters)"
        )
    return assembled


def _resolve_deepseek_api_key(explicit_key: str | None, loaded_cfg: dict[str, Any]) -> str | None:
    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    llm_cfg = loaded_cfg.get("deepseek_api")
    llm_cfg_dict = llm_cfg if isinstance(llm_cfg, dict) else {}

    candidates = (
        explicit_key,
        os.getenv("DEEPSEEK_SEARCH_API_KEY"),
        os.getenv("SEARCH_ENGINE_API_KEY_DEEPSEEK"),
        search_cfg_dict.get("deepseek_search_api_key"),
        os.getenv("DEEPSEEK_API_KEY"),
        llm_cfg_dict.get("api_key"),
    )
    for candidate in candidates:
        resolved = _normalize_secret(candidate)
        if resolved:
            return resolved
    return None


def _resolve_deepseek_api_url(explicit_url: str | None, loaded_cfg: dict[str, Any]) -> str:
    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    candidates = (
        explicit_url,
        os.getenv("DEEPSEEK_SEARCH_API_URL"),
        os.getenv("SEARCH_ENGINE_API_URL_DEEPSEEK"),
        search_cfg_dict.get("deepseek_search_api_url"),
    )
    for candidate in candidates:
        resolved = _normalize_url(candidate)
        if resolved:
            return resolved
    return DEEPSEEK_DEFAULT_API_URL


def _resolve_deepseek_need_content(explicit_need_content: Any, loaded_cfg: dict[str, Any]) -> bool:
    explicit_parsed = _parse_optional_bool(explicit_need_content, field_name="need_content")
    if explicit_parsed is not None:
        return explicit_parsed

    env_parsed = _parse_optional_bool(
        os.getenv("DEEPSEEK_SEARCH_NEED_CONTENT"),
        field_name="need_content",
    )
    if env_parsed is not None:
        return env_parsed

    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    cfg_parsed = _parse_optional_bool(
        search_cfg_dict.get("deepseek_search_need_content"),
        field_name="need_content",
    )
    return bool(cfg_parsed) if cfg_parsed is not None else False


def search_web_deepseek(
    search_query: str,
    result_count: int = 10,
    site_whitelist: list[str] | str | None = None,
    site_blacklist: list[str] | str | None = None,
    exactTerms: str | None = None,
    excludeTerms: str | None = None,
    need_content: bool | str | None = None,
    ori_question: str | None = None,
    localization: str | None = None,
    deepseek_api_key: str | None = None,
    deepseek_api_url: str | None = None,
) -> dict[str, Any]:
    """Query DeepSeek's standalone Search API and return raw JSON results."""
    query = build_deepseek_query(
        search_query=search_query,
        site_whitelist=site_whitelist,
        site_blacklist=site_blacklist,
        exact_terms=exactTerms,
        exclude_terms=excludeTerms,
    )

    if type(result_count) is not int or not (DEEPSEEK_MIN_COUNT <= result_count <= DEEPSEEK_MAX_COUNT):
        raise WebSearchValidationError(
            f"DeepSeek result_count must be an integer between {DEEPSEEK_MIN_COUNT} and {DEEPSEEK_MAX_COUNT}"
        )

    raw_cfg = get_loaded_config()
    loaded_cfg = raw_cfg if isinstance(raw_cfg, dict) else {}

    resolved_need_content = _resolve_deepseek_need_content(need_content, loaded_cfg)

    payload: dict[str, Any] = {
        "query": query,
        "count": result_count,
        "need_content": resolved_need_content,
    }

    if ori_question is not None:
        cleaned_ori = _clean_text(ori_question)
        if not cleaned_ori or len(cleaned_ori) > DEEPSEEK_MAX_QUERY_CHARS:
            raise WebSearchValidationError(
                f"DeepSeek ori_question must be between 1 and {DEEPSEEK_MAX_QUERY_CHARS} characters"
            )
        payload["ori_question"] = cleaned_ori

    if localization is not None:
        cleaned_loc = _clean_text(localization)
        if cleaned_loc:
            try:
                ipaddress.ip_address(cleaned_loc)
            except ValueError as exc:
                raise WebSearchValidationError("DeepSeek localization must be a valid IP address") from exc
            payload["localization"] = cleaned_loc

    api_key = _resolve_deepseek_api_key(deepseek_api_key, loaded_cfg)
    if not api_key:
        raise ValueError("Please provide a valid DeepSeek API key")

    api_url = _resolve_deepseek_api_url(deepseek_api_url, loaded_cfg)
    _enforce_provider_outbound_policy(api_url, source="websearch_deepseek")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout = DEEPSEEK_CONTENT_TIMEOUT_S if resolved_need_content else DEEPSEEK_DEFAULT_TIMEOUT_S
    max_bytes = DEEPSEEK_CONTENT_MAX_BYTES if resolved_need_content else DEEPSEEK_DEFAULT_MAX_BYTES

    from tldw_Server_API.app.core.http_client import fetch_json

    return fetch_json(
        method="POST",
        url=api_url,
        headers=headers,
        json=payload,
        timeout=timeout,
        max_bytes=max_bytes,
    )


def _parse_finite_score(raw_score: Any) -> float | None:
    if raw_score is None or isinstance(raw_score, bool):
        return None
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def parse_deepseek_results(
    deepseek_search_results: Any,
    web_search_results_dict: dict[str, Any],
) -> None:
    """Normalize DeepSeek Search API results into tldw's shared result shape."""
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        if not isinstance(deepseek_search_results, dict):
            _set_processing_error(
                web_search_results_dict,
                "Error processing DeepSeek results: invalid payload",
            )
            return

        raw_items = deepseek_search_results.get("results")
        if raw_items is not None and not isinstance(raw_items, list):
            _set_processing_error(
                web_search_results_dict,
                "Error processing DeepSeek results: invalid results payload",
            )
            return

        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            snippet_text = str(item.get("snippet") or "").strip()
            summary_text = str(item.get("summary") or "").strip()
            full_content = str(item.get("content") or "").strip()

            primary_content = full_content or summary_text or snippet_text
            display_snippet = snippet_text or _truncate_text(summary_text or full_content)
            metadata: dict[str, Any] = {
                "date_published": None,
                "author": None,
                "source": extract_domain(url) if url else None,
                "language": None,
                "relevance_score": _parse_finite_score(item.get("rerank_score")),
                "snippet": display_snippet,
            }
            if summary_text:
                metadata["summary"] = summary_text

            web_search_results_dict["results"].append(
                {
                    "title": title,
                    "url": url,
                    "content": primary_content,
                    "metadata": metadata,
                }
            )

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing DeepSeek results")
```

- [ ] **Step 4: Run provider, parser, and Hypothesis tests**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py \
  tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add \
  tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py \
  tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py
git commit -m "feat(websearch): implement DeepSeek search provider and parser (TASK-16146)"
```

---

### Task 4: Dispatch, Facade, Workflow `ori_question` & `error_type` Wiring + Phase 6 Compatibility

**Files:**
- Modify: `tldw_Server_API/app/core/Web_Scraping/search/dispatch.py:1-55,230-285,380-405`
- Modify: `tldw_Server_API/app/core/Web_Scraping/search/workflow.py:365-470`
- Modify: `tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py:117-135`
- Modify: `tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py:25-42,187-230`
- Modify: `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py` (dispatch, workflow, HTTP 401/429/5xx, egress denial tests)

**Interfaces:**
- Consumes: `search_providers.deepseek.{build_deepseek_query, parse_deepseek_results, search_web_deepseek}`, `search_support.WebSearchValidationError`, `core.exceptions.EgressPolicyError`.
- Produces:
  - `dispatch.perform_websearch` handles `"deepseek"`, returns `{"processing_error": str(e), "error_type": "validation_error"}` on `WebSearchValidationError`, and returns `{"processing_error": f"Error performing web search: Blocked by outbound policy: {e}"}` on `EgressPolicyError`.
  - `workflow.generate_and_search` auto-attaches `deepseek_ori_question` via shallow copy on `idx > 0` when `1 <= len <= 128`, and sets `web_search_results_dict["error_type"] = "validation_error"` when zero results succeed and every observed error was a validation error.
  - `WebSearch_APIs` re-exports `build_deepseek_query`, `search_web_deepseek`, `parse_deepseek_results`.

- [ ] **Step 1: Add failing dispatch, workflow, HTTP error, and Phase 6 compatibility tests**

Append dispatch/workflow/error tests to `tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py`:

```python
def test_dispatch_deepseek_propagates_validation_and_egress_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
    from tldw_Server_API.app.core.Web_Scraping.search import dispatch

    # Validation error preserves safe message + error_type
    val_out = dispatch.perform_websearch("deepseek", "a" * 129, "US", "en", "en", 5)
    assert val_out["error_type"] == "validation_error"
    assert "128-character limit" in val_out["processing_error"]

    # Transport-level EgressPolicyError maps cleanly to outbound policy message
    monkeypatch.setattr(
        dispatch,
        "search_web_deepseek",
        Mock(side_effect=EgressPolicyError("Private IP blocked")),
    )
    egress_out = dispatch.perform_websearch("deepseek", "valid query", "US", "en", "en", 5)
    assert "Blocked by outbound policy:" in egress_out["processing_error"]

    # HTTP 401 / 429 / 5xx NetworkError does not leak API key or crash
    monkeypatch.setattr(
        dispatch,
        "search_web_deepseek",
        Mock(side_effect=NetworkError("HTTP 429 Too Many Requests")),
    )
    net_out = dispatch.perform_websearch("deepseek", "valid query", "US", "en", "en", 5)
    assert net_out == {"processing_error": "Error performing web search"}


def test_generate_and_search_passes_ori_question_without_mutating_caller_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    calls: list[dict] = []

    def fake_perform_websearch(**kwargs):
        calls.append(kwargs)
        return {"results": [{"title": "T", "url": "https://example.com", "content": "C", "metadata": {}}]}

    monkeypatch.setattr(workflow, "perform_websearch", fake_perform_websearch)
    monkeypatch.setattr(workflow, "analyze_question", lambda *_a, **_kw: {"sub_questions": ["sub one"]})
    monkeypatch.setattr(workflow.time, "sleep", lambda _s: None)

    caller_params = {"engine": "deepseek", "subquery_generation": True, "subquery_generation_llm": "openai"}
    workflow.generate_and_search("Short root question?", caller_params)

    assert "deepseek_ori_question" not in caller_params
    assert calls[0]["search_params"].get("deepseek_ori_question") is None
    assert calls[1]["search_params"].get("deepseek_ori_question") == "Short root question?"


def test_generate_and_search_marks_validation_error_type_when_all_queries_fail_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    monkeypatch.setattr(
        workflow,
        "perform_websearch",
        lambda **_kwargs: {
            "processing_error": "DeepSeek search query exceeds the 128-character limit (150 characters)",
            "error_type": "validation_error",
        },
    )
    out = workflow.generate_and_search("x" * 150, {"engine": "deepseek", "subquery_generation": False})
    assert out["web_search_results_dict"]["error_type"] == "validation_error"
    assert "128-character limit" in out["web_search_results_dict"]["error"]
```

In `tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py`:
- Add `"api.deepseek.com"` to `phase6_dns` allowlist (line 31).
- In `test_phase6_json_provider_requests`, add `deepseek_search_api_key="fixture-key"` to `phase6_config["search_engines"].update(...)` and add the parametrize tuple:
```python
        (
            "deepseek",
            {},
            "https://api.deepseek.com/v1/tools/search",
            {"query": "fixture", "count": 2, "need_content": False},
            20.0,
            {"results": [{"url": ARTICLE_URL, "title": "Fixture", "summary": "Fixture excerpt"}]},
        ),
```
- Update `test_phase6_json_provider_exports` decorator to `@pytest.mark.parametrize("provider", ["tavily", "exa", "firecrawl", "deepseek"])`.

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py \
  tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py -k "deepseek"
```
Expected: FAIL (dispatch does not handle `"deepseek"` yet; `WebSearch_APIs` does not export `search_web_deepseek`).

- [ ] **Step 3: Implement `dispatch.py`, `workflow.py`, and `WebSearch_APIs.py` changes**

1. In `tldw_Server_API/app/core/Web_Scraping/search/dispatch.py`:
   - Import `EgressPolicyError` from `tldw_Server_API.app.core.exceptions`.
   - Import `parse_deepseek_results, search_web_deepseek` from `tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek`.
   - Import `WebSearchValidationError` from `tldw_Server_API.app.core.Web_Scraping.search_support`.
   - In `perform_websearch`:
```python
        elif search_engine.lower() == "deepseek":
            web_search_results = search_web_deepseek(
                search_query=search_query,
                result_count=result_count,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
                exactTerms=exactTerms,
                excludeTerms=excludeTerms,
                need_content=(search_params or {}).get("deepseek_need_content"),
                ori_question=(search_params or {}).get("deepseek_ori_question"),
                localization=(search_params or {}).get("deepseek_localization"),
            )
```
   - Update exception handlers at bottom of `perform_websearch`:
```python
    except WebSearchValidationError as e:
        return {"processing_error": str(e), "error_type": "validation_error"}
    except EgressPolicyError as e:
        return {"processing_error": f"Error performing web search: Blocked by outbound policy: {e}"}
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as e:
        error_text = str(e)
        if error_text.startswith("Blocked by outbound policy:"):
            return {"processing_error": f"Error performing web search: {error_text}"}
        logging.error("Error performing web search")
        return {"processing_error": "Error performing web search"}
```
   - In `process_web_search_results`:
```python
        elif search_engine.lower() == "deepseek":
            parse_deepseek_results(search_results, web_search_results_dict)
```

2. In `tldw_Server_API/app/core/Web_Scraping/search/workflow.py` (`generate_and_search`):
   - Track `observed_validation_error_count = 0` alongside `observed_provider_errors`.
   - Inside `for idx, q in enumerate(all_queries):`:
     Build `call_search_params = search_params`:
```python
        call_search_params = search_params
        if (
            idx > 0
            and str(search_params.get("engine") or "").strip().lower() == "deepseek"
            and search_params.get("deepseek_ori_question") is None
        ):
            root_question = re.sub(r"[\r\n\t]+", " ", str(question or "")).strip()
            if 1 <= len(root_question) <= 128:
                call_search_params = {**search_params, "deepseek_ori_question": root_question}
```
     Pass `search_params=call_search_params` into `perform_websearch(...)`.
   - When `raw_results.get("processing_error")` is recorded, increment `observed_validation_error_count` if `raw_results.get("error_type") == "validation_error"`.
   - At finalization (`elif observed_provider_errors:`):
```python
    elif observed_provider_errors:
        web_search_results_dict["error"] = observed_provider_errors[0]
        if observed_validation_error_count == len(observed_provider_errors):
            web_search_results_dict["error_type"] = "validation_error"
```

3. In `tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py`:
   Re-export `build_deepseek_query`, `parse_deepseek_results`, `search_web_deepseek` from `tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek`.

- [ ] **Step 4: Run tests to verify they pass**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py \
  tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add \
  tldw_Server_API/app/core/Web_Scraping/search/dispatch.py \
  tldw_Server_API/app/core/Web_Scraping/search/workflow.py \
  tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py \
  tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py
git commit -m "feat(websearch): wire DeepSeek into dispatch, workflow, and facade (TASK-16146)"
```

---

### Task 5: REST Endpoint (`websearch_schemas.py`, `research.py`) & MCP (`web_search_module.py`) Integration

**Files:**
- Modify: `tldw_Server_API/app/api/v1/schemas/websearch_schemas.py:1-105`
- Modify: `tldw_Server_API/app/api/v1/endpoints/research.py:81-105,390-420`
- Modify: `tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py:212-285`
- Test: `tldw_Server_API/tests/WebSearch/unit/test_request_schema.py`
- Test: `tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py`
- Test: `tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py`

**Interfaces:**
- Consumes: `search_providers.deepseek.build_deepseek_query`, `search_support.WebSearchValidationError`.
- Produces:
  - `WebSearchRequest.deepseek_need_content: Optional[bool] = None` + model validator raising Pydantic `ValidationError` (HTTP `422`) when `engine == "deepseek"` and assembled query exceeds 128 chars.
  - `research._get_phase1_fatal_error` returns HTTP `422` when `web_results.get("error_type") == "validation_error"`.
  - `WebSearchModule._validate` validates DeepSeek queries and raises `WebToolError("invalid_arguments", ...)` on failure; `_normalize` maps `error_type == "validation_error"` to `invalid_arguments`.

- [ ] **Step 1: Add failing REST schema, REST endpoint, and MCP tests**

1. Append to `tldw_Server_API/tests/WebSearch/unit/test_request_schema.py`:
```python
def test_websearch_request_accepts_deepseek_and_need_content():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    payload = WebSearchRequest(
        query="deepseek search api",
        engine="deepseek",
        deepseek_need_content=True,
    )
    assert payload.engine == "deepseek"
    assert payload.deepseek_need_content is True


def test_websearch_request_rejects_deepseek_query_over_128_chars():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    with pytest.raises(ValidationError, match="128-character limit"):
        WebSearchRequest(
            query="a" * 115,
            engine="deepseek",
            site_blacklist=["very-long-domain.example.com"],
        )
```

2. Append to `tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py`:
```python
def test_websearch_deepseek_engine_and_validation_error(monkeypatch):
    from tldw_Server_API.app.core.Web_Scraping.search import workflow

    captured: dict = {}

    def fake_perform_websearch(search_engine, search_query, *args, **kwargs):
        captured["engine"] = search_engine
        captured["search_params"] = kwargs.get("search_params")
        return {
            "results": [
                {
                    "title": "DeepSeek Result",
                    "url": "https://api-docs.deepseek.com/",
                    "content": "Summary text",
                    "metadata": {"snippet": "Short snippet", "relevance_score": 2.5},
                }
            ],
            "total_results_found": 1,
            "search_time": 0.02,
        }

    monkeypatch.setattr(workflow, "perform_websearch", fake_perform_websearch)
    app = _mini_app_with_user()
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/research/websearch",
            json={
                "query": "deepseek api",
                "engine": "deepseek",
                "result_count": 3,
                "deepseek_need_content": True,
                "aggregate": False,
            },
        )
        assert resp.status_code == 200
        assert captured["engine"] == "deepseek"
        assert captured["search_params"]["deepseek_need_content"] is True

        bad = client.post(
            "/api/v1/research/websearch",
            json={"query": "x" * 129, "engine": "deepseek", "aggregate": False},
        )
        assert bad.status_code == 422
```

3. Append to `tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py`:
```python
async def test_deepseek_engine_exposed_and_rejects_overlong_query() -> None:
    backend = _FakeBackend(_ok_payload(engine="deepseek", query="deepseek api"))
    module = _module(backend)

    tools = await module.get_tools()
    assert "deepseek" in tools[0]["inputSchema"]["properties"]["engine"]["enum"]

    ok = await module.execute_tool("web.search", {"query": "deepseek api", "engine": "deepseek"})
    assert ok["ok"] is True
    assert ok["engine"] == "deepseek"

    too_long = await module.execute_tool(
        "web.search",
        {"query": "a" * 120, "engine": "deepseek", "site_whitelist": ["example.com"]},
    )
    assert too_long["ok"] is False
    assert too_long["error"]["reason_code"] == "invalid_arguments"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_request_schema.py \
  tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py -k deepseek \
  tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py -k deepseek
```
Expected: FAIL (`deepseek_need_content` missing, >128-char query not rejected with 422/`invalid_arguments`).

- [ ] **Step 3: Implement REST schema, endpoint, and MCP validation updates**

1. In `tldw_Server_API/app/api/v1/schemas/websearch_schemas.py`:
   - Import `model_validator` from `pydantic` and `build_deepseek_query` from `tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek`.
   - Add field under `# Provider overrides`:
```python
    deepseek_need_content: Optional[bool] = Field(
        default=None,
        description="When engine=deepseek, request full webpage content in results (default: server config, false).",
    )
```
   - Add model validator on `WebSearchRequest`:
```python
    @model_validator(mode="after")
    def validate_provider_constraints(self) -> "WebSearchRequest":
        if self.engine == "deepseek":
            build_deepseek_query(
                search_query=self.query,
                site_blacklist=self.site_blacklist,
                exact_terms=self.exactTerms,
                exclude_terms=self.excludeTerms,
            )
        return self
```

2. In `tldw_Server_API/app/api/v1/endpoints/research.py`:
   - In `_get_phase1_fatal_error`:
```python
    if not error_message:
        return None

    if web_results.get("error_type") == "validation_error":
        return HTTPException(status_code=422, detail=str(error_message))

    return HTTPException(status_code=502, detail="Websearch failed")
```
   - In `websearch_endpoint`, add `"deepseek_need_content": payload.deepseek_need_content,` to `search_params`.

3. In `tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py`:
   - In `_validate(...)`, after validating `site_whitelist` and `site_blacklist`:
```python
        if engine == "deepseek":
            from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
                build_deepseek_query,
            )
            from tldw_Server_API.app.core.Web_Scraping.search_support import (
                WebSearchValidationError,
            )

            try:
                build_deepseek_query(
                    search_query=query,
                    site_whitelist=site_whitelist,
                    site_blacklist=site_blacklist,
                )
            except WebSearchValidationError as exc:
                raise WebToolError("invalid_arguments", str(exc)) from exc
```
   - In `_normalize(...)`, right after `if error_text:`:
```python
        if error_text:
            if payload.get("error_type") == "validation_error":
                raise WebToolError("invalid_arguments", str(error_text))
            if "outbound policy" in str(error_text).lower():
                raise WebToolError("outbound_policy_denied", "Outbound policy denied the search provider.")
            raise WebToolError("search_failed", "Web search failed.")
```

- [ ] **Step 4: Run tests to verify they pass**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_request_schema.py \
  tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add \
  tldw_Server_API/app/api/v1/schemas/websearch_schemas.py \
  tldw_Server_API/app/api/v1/endpoints/research.py \
  tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py \
  tldw_Server_API/tests/WebSearch/unit/test_request_schema.py \
  tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py
git commit -m "feat(websearch): expose DeepSeek validation and options on REST and MCP (TASK-16146)"
```

---

### Task 6: Deep Research (`Research/providers/web.py`) & Workflows (`Workflows/adapters/rag/search.py`) Integration

**Files:**
- Modify: `tldw_Server_API/app/core/Research/providers/web.py:79-85`
- Modify: `tldw_Server_API/app/core/Workflows/adapters/rag/_config.py:78-92`
- Modify: `tldw_Server_API/app/core/Workflows/adapters/rag/search.py:305-405`
- Test: `tldw_Server_API/tests/Research/test_research_provider_config.py`
- Test: `tldw_Server_API/tests/Research/test_research_provider_adapters.py`
- Test: `tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py`

**Interfaces:**
- Consumes: `search_providers.deepseek.build_deepseek_query`, `search_support.WebSearchValidationError`.
- Produces:
  - `WebResearchProvider.search` raises `ValueError(str(payload["processing_error"]))` when `processing_error` is present and `results` is absent/invalid.
  - `WebSearchConfig.deepseek_need_content: bool | None = None`.
  - `run_web_search_adapter` preserves `None` when `deepseek_need_content` is omitted, validates DeepSeek queries after template render + `auto_query_rewrite` and before `is_test_mode()`, and returns `{"error": "validation_error", "detail": ..., "query": query}` on failure.

- [ ] **Step 1: Add failing Deep Research and Workflow tests**

1. Append to `tldw_Server_API/tests/Research/test_research_provider_config.py`:
```python
def test_resolve_provider_config_accepts_deepseek_web_engine():
    from tldw_Server_API.app.core.Research.providers.config import resolve_provider_config

    resolved = resolve_provider_config({"web": {"engine": "deepseek", "result_count": 4}})
    assert resolved["web"]["engine"] == "deepseek"
    assert resolved["web"]["result_count"] == 4
```

2. Append to `tldw_Server_API/tests/Research/test_research_provider_adapters.py`:
```python
@pytest.mark.asyncio
async def test_web_provider_surfaces_processing_error_for_overlong_deepseek_query(monkeypatch):
    from tldw_Server_API.app.core.Research.providers.web import WebResearchProvider

    monkeypatch.setattr(
        "tldw_Server_API.app.core.Research.providers.web.is_test_mode",
        lambda: False,
    )
    provider = WebResearchProvider(
        search_fn=lambda **_kwargs: {
            "processing_error": "DeepSeek search query exceeds the 128-character limit (140 characters)",
            "error_type": "validation_error",
        }
    )

    with pytest.raises(ValueError, match="128-character limit"):
        await provider.search(
            focus_area="f" * 80,
            query="q" * 80,
            owner_user_id="1",
            config={"engine": "deepseek", "result_count": 3},
        )
```

3. Append to `tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py`:
```python
    async def test_web_search_adapter_deepseek_validates_after_template_and_preserves_none_need_content(
        self, monkeypatch, base_context
    ):
        from tldw_Server_API.app.core.Web_Scraping import WebSearch_APIs as ws
        from tldw_Server_API.app.core.Workflows.adapters.rag.search import run_web_search_adapter

        # Validation runs BEFORE is_test_mode() short-circuit
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Workflows.adapters.rag.search.is_test_mode",
            lambda: True,
        )
        overlong = await run_web_search_adapter(
            {"engine": "deepseek", "query": "x" * 129},
            base_context,
        )
        assert overlong["error"] == "validation_error"
        assert "128-character limit" in overlong["detail"]

        # When omitted, deepseek_need_content stays None (does not override server default)
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Workflows.adapters.rag.search.is_test_mode",
            lambda: False,
        )
        captured: dict = {}

        def fake_perform_websearch(**kwargs):
            captured.update(kwargs)
            return {
                "results": [
                    {"title": "DS", "url": "https://api-docs.deepseek.com/", "content": "Summary"}
                ]
            }

        monkeypatch.setattr(ws, "perform_websearch", fake_perform_websearch)
        ok = await run_web_search_adapter(
            {"engine": "deepseek", "query": "hello deepseek"},
            base_context,
        )
        assert ok["count"] == 1
        assert captured["search_engine"] == "deepseek"
        assert captured["search_params"]["deepseek_need_content"] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/Research/test_research_provider_config.py \
  tldw_Server_API/tests/Research/test_research_provider_adapters.py -k deepseek \
  tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py -k deepseek
```
Expected: FAIL (`WebResearchProvider` raises generic invalid results error; Workflow returns simulated results in test mode instead of `validation_error`).

- [ ] **Step 3: Implement Deep Research & Workflow updates**

1. In `tldw_Server_API/app/core/Research/providers/web.py:80-83`:
```python
        raw_results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_results, list):
            processing_error = payload.get("processing_error") if isinstance(payload, dict) else None
            if processing_error:
                raise ValueError(str(processing_error))
            raise ValueError("web search returned invalid results payload")
```

2. In `tldw_Server_API/app/core/Workflows/adapters/rag/_config.py` (`WebSearchConfig`):
```python
    deepseek_need_content: bool | None = Field(
        None,
        description=(
            "When engine=deepseek, request full webpage content via DeepSeek Search API "
            "(independent of local fetch_content scraping)."
        ),
    )
```

3. In `tldw_Server_API/app/core/Workflows/adapters/rag/search.py`:
   - Near line 311, parse `deepseek_need_content` preserving `None`:
```python
    raw_deepseek_need_content = _cfg("deepseek_need_content", "deepseekNeedContent")
    deepseek_need_content: bool | None = (
        None
        if raw_deepseek_need_content is None
        else _as_bool(raw_deepseek_need_content, default=False)
    )
```
   - Immediately **after** the `if auto_query_rewrite:` block and **before** `if is_test_mode():`:
```python
    if engine == "deepseek":
        from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
            build_deepseek_query,
        )
        from tldw_Server_API.app.core.Web_Scraping.search_support import (
            WebSearchValidationError,
        )

        try:
            build_deepseek_query(
                search_query=query,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
                exact_terms=exact_terms,
                exclude_terms=exclude_terms,
            )
        except WebSearchValidationError as exc:
            return {"error": "validation_error", "detail": str(exc), "query": query}
```
   - Pass `"deepseek_need_content": deepseek_need_content` inside `search_params={...}` in `ws.perform_websearch(...)`.
   - When `raw_results.get("processing_error")`:
```python
        if raw_results.get("processing_error"):
            if raw_results.get("error_type") == "validation_error":
                return {
                    "error": "validation_error",
                    "detail": str(raw_results["processing_error"]),
                    "query": query,
                }
            return {"error": "search_error", "query": query}
```

- [ ] **Step 4: Run tests to verify they pass**

Run:
```bash
source ../../.venv/bin/activate && python -m pytest -v \
  tldw_Server_API/tests/Research/test_research_provider_config.py \
  tldw_Server_API/tests/Research/test_research_provider_adapters.py \
  tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py
```
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add \
  tldw_Server_API/app/core/Research/providers/web.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/_config.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/search.py \
  tldw_Server_API/tests/Research/test_research_provider_config.py \
  tldw_Server_API/tests/Research/test_research_provider_adapters.py \
  tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py
git commit -m "feat(websearch): wire DeepSeek validation and options into Deep Research and Workflows (TASK-16146)"
```

---

### Task 7: ADR-152 (+ Published Mirror), Module Docs, Contract Artifacts, Security Gate & Backlog Update

**Files:**
- Create: `Docs/ADR/152-canonical-backend-search-engine-registry.md`
- Create: `Docs/Published/ADR/152-canonical-backend-search-engine-registry.md`
- Modify: `Docs/ADR/README.md`
- Modify: `Docs/Published/ADR/README.md`
- Modify: `tldw_Server_API/app/core/Web_Scraping/README.md:65-86,178-188`
- Regenerate: `Docs/Design/web_scraping_refactor_import_inventory.json`
- Regenerate: `Docs/Design/WebScraping_Refactor_Import_Inventory.md`
- Regenerate: `apps/packages/api-types/openapi.fingerprint.json` (verify `apps/packages/api-types/paths.d.ts`)
- Update via `backlog-py`: `backlog/tasks/task-16146 - Add-DeepSeek-web-search-provider-and-canonical-backend-search-engine-registry.md`

**Interfaces:**
- Consumes: All modules and schemas from Tasks 1–6.
- Produces: Synchronized ADR-152, updated module docs, refreshed import inventory and OpenAPI fingerprint, clean Bandit scan, and updated `TASK-16146`.

- [ ] **Step 1: Create `Docs/ADR/152-canonical-backend-search-engine-registry.md` and mirror to `Docs/Published/ADR/`**

Write `Docs/ADR/152-canonical-backend-search-engine-registry.md`:

```markdown
# ADR-152: Canonical backend search-engine capability registry and validation boundary

**Status:** Proposed
**Date:** 2026-12-09
**Backfilled from:** not backfilled
**Decision owner:** Project maintainer and design review
**Related task:** TASK-16146
**Related spec/plan:** `Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md`, `Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md`

## Decision

Establish `tldw_Server_API/app/core/Web_Scraping/search/registry.py` as the single stdlib-only canonical owner of backend web-search engine capabilities, aliases, and per-surface allowlists (REST, MCP, Deep Research, Workflows, and `Utils`), and distinguish caller input validation failures (`WebSearchValidationError`) from server-side credential/provider errors across those surfaces.

## Context

Backend search-engine allowlists were previously duplicated across six modules (`websearch_schemas.py`, `web_search_module.py`, `Research/providers/config.py`, `Workflows/adapters/rag/_config.py`, `Workflows/adapters/rag/search.py`, and `Utils.py`) with intentional per-surface exclusions (for example, `4chan` on REST only, deprecated stubs excluded from MCP). Adding the DeepSeek Search provider (`POST https://api.deepseek.com/v1/tools/search`) also introduced strict caller-visible input limits (128-character Unicode query limit, strict `count` range, IP-only `localization`) that were previously swallowed into generic `"Error performing web search"` / HTTP `502` responses by `search/dispatch.py`.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Keep six separate hardcoded allowlists and append `"deepseek"` to each | Perpetuates multi-file drift whenever search providers are added or retired. |
| Flatten all surfaces into one shared allowlist without capability flags | Breaks intentional surface exclusions (e.g., exposing `4chan` to MCP/Workflows or changing existing Deep Research tests). |
| Surface all `ValueError` messages verbatim from `search/dispatch.py` | Risks leaking server-side credential or configuration details (such as missing API keys) to untrusted callers. |

## Consequences

- Adding or changing a backend search engine requires registering one `SearchEngineSpec` in `Web_Scraping/search/registry.py` (alongside its `search_providers/` adapter and `search/dispatch.py` branch).
- `registry.py` stays stdlib-only so `Utils.py` and higher layers can import it without circular imports or startup I/O.
- Callers receive explicit `422` / `invalid_arguments` / `validation_error` responses for `WebSearchValidationError` inputs, while missing server credentials and transport errors stay redacted and non-leaky.
- Search providers continue to enforce ordinary raw outbound egress policy (`ADR-026`, `ADR-090`) unless granted an explicit separate ADR.

The ADR number is local to this unpublished branch and must be checked against `origin/dev` before merge.
```

Add this row to the `## Index` table in `Docs/ADR/README.md`:

```markdown
| [ADR-152](152-canonical-backend-search-engine-registry.md) | Proposed | Use `Web_Scraping/search/registry.py` as the canonical stdlib-only owner of backend search-engine capabilities/allowlists and separate `WebSearchValidationError` from server credential errors. |
```

Then copy `Docs/ADR/152-canonical-backend-search-engine-registry.md` and `Docs/ADR/README.md` to `Docs/Published/ADR/` identically.

- [ ] **Step 2: Update `tldw_Server_API/app/core/Web_Scraping/README.md`**

In `Web Search Ownership` (around line 70), add `- search/registry.py owns the canonical backend search-engine capability catalog, aliases, and per-surface allowlists.`
In `Extension Points` (around line 180), replace `update search/dispatch.py and SUPPORTED_WEBSEARCH_ENGINES` with `register the engine in search/registry.py and update search/dispatch.py`.

- [ ] **Step 3: Regenerate compatibility import inventory and OpenAPI contract artifacts**

Run:
```bash
source ../../.venv/bin/activate
python Helper_Scripts/web_scraping_refactor_inventory.py \
  --root . \
  --json Docs/Design/web_scraping_refactor_import_inventory.json \
  --markdown Docs/Design/WebScraping_Refactor_Import_Inventory.md
python Helper_Scripts/export_openapi_schema.py \
  --fingerprint apps/packages/api-types/openapi.fingerprint.json \
  --paths apps/packages/api-types/paths.d.ts
python Helper_Scripts/export_openapi_schema.py \
  --check apps/packages/api-types/openapi.fingerprint.json \
  --check-paths apps/packages/api-types/paths.d.ts
```
Expected: All commands exit 0.

- [ ] **Step 4: Run full targeted test suite + contract/parity tests + Bandit touched-scope gate**

Run:
```bash
source ../../.venv/bin/activate
python -m pytest -v \
  tldw_Server_API/tests/WebSearch/unit/test_search_engine_registry.py \
  tldw_Server_API/tests/WebSearch/unit/test_deepseek_provider.py \
  tldw_Server_API/tests/WebSearch/unit/test_parsers_extended.py \
  tldw_Server_API/tests/WebSearch/unit/test_request_schema.py \
  tldw_Server_API/tests/WebSearch/integration/test_websearch_engines_endpoint.py \
  tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py \
  tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py \
  tldw_Server_API/app/core/MCP_unified/tests/test_web_search_module.py \
  tldw_Server_API/tests/Research/test_research_provider_config.py \
  tldw_Server_API/tests/Research/test_research_provider_adapters.py \
  tldw_Server_API/tests/Workflows/adapters/test_rag_adapters.py \
  tldw_Server_API/tests/CI/test_openapi_contract_artifacts.py \
  tldw_Server_API/tests/Docs/test_published_onboarding_parity.py

python -m bandit -q -ll \
  tldw_Server_API/app/core/config.py \
  tldw_Server_API/Config_Files/provider_key_migration.py \
  tldw_Server_API/app/core/Web_Scraping/search/registry.py \
  tldw_Server_API/app/core/Web_Scraping/search_providers/deepseek.py \
  tldw_Server_API/app/core/Web_Scraping/search/dispatch.py \
  tldw_Server_API/app/core/Web_Scraping/search/workflow.py \
  tldw_Server_API/app/core/Web_Scraping/search_support.py \
  tldw_Server_API/app/core/Web_Scraping/WebSearch_APIs.py \
  tldw_Server_API/app/core/Utils/Utils.py \
  tldw_Server_API/app/api/v1/schemas/websearch_schemas.py \
  tldw_Server_API/app/api/v1/endpoints/research.py \
  tldw_Server_API/app/core/MCP_unified/modules/implementations/web_search_module.py \
  tldw_Server_API/app/core/Research/providers/config.py \
  tldw_Server_API/app/core/Research/providers/web.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/_config.py \
  tldw_Server_API/app/core/Workflows/adapters/rag/search.py
```
Expected: 0 test failures, 0 Bandit medium/high findings.

- [ ] **Step 5: Update `TASK-16146` with verification summary and commit**

Run:
```bash
source ../../.venv/bin/activate
PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd . task edit TASK-16146 \
  -s "Done" --check-ac 1 --check-ac 2 --check-ac 3 --check-ac 4 \
  --ref Docs/superpowers/specs/2026-12-09-deepseek-search-provider-design.md \
  --ref Docs/superpowers/plans/2026-12-09-deepseek-search-provider.md \
  --ref Docs/ADR/152-canonical-backend-search-engine-registry.md \
  --final-summary "Implemented DeepSeek Search API provider (search_providers/deepseek.py) and canonical backend search-engine capability registry (search/registry.py) across REST, MCP, Deep Research, Workflows, and Utils, with fail-fast 128-char validation, ADR-152 (+ Published mirror), refreshed import/OpenAPI artifacts, offline unit/property/integration tests, and clean Bandit check."
```
Then commit:
```bash
git add \
  Docs/ADR/152-canonical-backend-search-engine-registry.md \
  Docs/ADR/README.md \
  Docs/Published/ADR/152-canonical-backend-search-engine-registry.md \
  Docs/Published/ADR/README.md \
  tldw_Server_API/app/core/Web_Scraping/README.md \
  Docs/Design/web_scraping_refactor_import_inventory.json \
  Docs/Design/WebScraping_Refactor_Import_Inventory.md \
  apps/packages/api-types/openapi.fingerprint.json \
  "backlog/tasks/task-16146 - Add-DeepSeek-web-search-provider-and-canonical-backend-search-engine-registry.md"
git commit -m "docs(websearch): add ADR-152, refresh contract artifacts, and complete TASK-16146"
```
