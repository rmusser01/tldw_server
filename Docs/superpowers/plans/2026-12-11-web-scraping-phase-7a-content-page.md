# Web Scraping Phase 7A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move `is_content_page` without changing any URL decision, caller behavior or pre-scrape analysis.

**Architecture:** Keep a single predicate in the existing filters module. The article library re-exports it and only the two identified consumers change import source.

**Tech Stack:** Python, pytest, existing AST import guards, inventory generator, backlog-py and Bandit.

**ADR check:** ADR required: no. [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md) remains unchanged; this preserves the injected filter contract.

[Reviewed design](../specs/2026-12-11-web-scraping-phase-7a-content-page-design.md) | TASK-16424 covers planning only. TASK-16425 completed both checkpoints. Final scoped suite: 362 passed. Independent reviews passed after isolating tenant policy in the Watchlists test.

---

### Execution checkpoints (TASK-16425)

Use two sequential implementers. Checkpoint A owns Tasks 1 and 2 together;
checkpoint B owns Task 3. The controller records the immutable baseline
(`75863214e0` for this run), runs Task 4 before each commit, regenerates the
inventory, updates backlog-py and commits only the reviewed checkpoint.
Each worker reinitializes paths below in its own shell and receives the
baseline and task ID explicitly. Never recalculate BASE after checkpoint A.
Require independent specification review followed by quality review at each
checkpoint; correct findings and recheck before advancing.

Before any source edits run the Task 4 pytest selection without the new file
and capture Bandit JSON for every existing touched Python file. Compare findings
by rule and code, not line. Record baseline failures separately.

### Task 1: Freeze legacy behavior before editing production

- [x] Start from current dev plus the approved docs. Search backlog-py for `is_content_page` and find or create a separate implementation task linked to TASK-16424 before editing. Record its ID as `TASK`. Activate the project venv. From the repository root define:

```bash
BASE=75863214e0
TASK=TASK-16425
W=tldw_Server_API/app/core/Web_Scraping
T=tldw_Server_API/tests/Web_Scraping
F=$T/test_phase7a_content_page.py
I=tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py
A=tldw_Server_API/app/core/Watchlists/fetchers.py
S=tldw_Server_API/app/services/enhanced_web_scraping_service.py
M=Docs/Design/WebScraping_Refactor_Import_Inventory.md
J=Docs/Design/web_scraping_refactor_import_inventory.json
refresh() {
    python Helper_Scripts/web_scraping_refactor_inventory.py --root . --json "$J" --markdown "$M"
}
git grep -n -E 'is_content_page|Article_Extractor_Lib\.(ContentTypeFilter|FilterChain|URLPatternFilter)' -- tldw_Server_API
python -m pytest -q "$I" "$T/test_phase4_consumer_imports.py"
```

Expect green tests and the two documented production consumers. Check dynamic lookups, patches, and annotation consumers too. Investigate drift before proceeding. Do not absorb unrelated inventory fixes.

- [x] Create `$F` with the following characterization tests. Expected values are literal, never calculated using the new function. Extend the matrix with all 19 literal exclusions in query strings on an allowed path so extension rejection cannot mask a missing pattern. Include a positive control.

```python
from inspect import signature
from typing import get_type_hints

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import filters


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://example.org/news/story", True),
        ("https://example.org/story.HTML?x=1", True),
        ("/story.php", True),
        ("/story.unknown", False),
        ("/file.PDF?download=1", False),
        ("/video.mp4", False),
        ("/images/foo.jpg", False),
        ("/file.zip", False),
        ("/TAG/story", False),
        ("/wp-admin/edit", False),
        ("https://login.example.org/story", False),
        ("/story?next=register", False),
        ("/story#checkout", False),
        ("/cartography", False),
        ("", True),
        ("http://[broken", True),
    ],
)
def test_content_page_contract(url, allowed):
    assert legacy.is_content_page(url) is allowed


def test_non_string_failure():
    with pytest.raises(AttributeError):
        legacy.is_content_page(1)
```

- [x] Run `python -m pytest -q "$F"`. These examples must pass on the original code. If any differ, verify and record the actual baseline before freezing it; do not fix the heuristic. Compare all exclusions to the source, including category, author, search, pagination, WordPress and account patterns.
- [x] Add this test to `$F` and repeat the command. Expect a failure specifically because `filters.is_content_page` is absent. Do not commit a red checkpoint.

```python
def test_owner_export_and_bound_default():
    predicate = filters.is_content_page
    assert legacy.is_content_page is predicate
    params = signature(legacy.scrape_and_convert_with_filter).parameters
    assert params["filter_function"].default is predicate
    params = signature(predicate).parameters
    assert list(params) == ["url"]
    assert params["url"].kind is params["url"].POSITIONAL_OR_KEYWORD
    assert params["url"].default is params["url"].empty
    assert get_type_hints(predicate) == {"url": str, "return": bool}
```

### Task 2: Move one function and preserve the facade

- [x] In `$W/filters.py` insert the original function verbatim between `URLPatternFilter` and `_RobotsStatus`. Verify the source still matches this baseline before moving it:

```python
def is_content_page(url: str) -> bool:
    """
    Determine if a URL is likely to be a content page.
    This is a basic implementation and may need to be adjusted based on the specific website structure.

    :param url: The URL to check
    :return: True if the URL is likely a content page, False otherwise
    """
    # Exclude common non-content pages
    exclude_patterns = [
        "/tag/",
        "/category/",
        "/author/",
        "/search/",
        "/page/",
        "wp-content",
        "wp-includes",
        "wp-json",
        "wp-admin",
        "login",
        "register",
        "cart",
        "checkout",
        "account",
        ".jpg",
        ".png",
        ".gif",
        ".pdf",
        ".zip",
    ]
    chain = FilterChain(
        [ContentTypeFilter(), URLPatternFilter(include_patterns=None, exclude_patterns=exclude_patterns)]
    )
    return chain.apply(url)
```

- [x] In `$W/Article_Extractor_Lib.py` remove only that definition and add the direct binding to the existing import block. Retain the other classes and all call sites.

```python
from tldw_Server_API.app.core.Web_Scraping.filters import (
    ContentTypeFilter,
    FilterChain,
    URLPatternFilter,
    is_content_page,
)
```

- [x] Run `refresh` because the new compatibility test can add an inventory entry. Run `python -m pytest -q "$F" "$T/test_filters_and_robots.py" "$T/test_phase4_article_compatibility.py" "$I"`. Expect green. Same-object assertions make the frozen matrix apply to both paths. Verify fresh interpreter imports in both orders:

```bash
python -c 'from tldw_Server_API.app.core.Web_Scraping import filters as f, Article_Extractor_Lib as a; assert f.is_content_page is a.is_content_page'
python -c 'from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as a, filters as f; assert f.is_content_page is a.is_content_page'
```

- [x] Review `git diff -- "$M" "$J"`. Commit the green owner change with the new tests, regenerated files and associated task record after the checks in Task 4. Keep both legacy consumer exceptions until Task 3.

### Task 3: Require the canonical import, then migrate callers

- [x] Before changing callers, exercise real Watchlists sitemap and HTML fallback with mocked transport and test mode off. Assert both allowed and excluded links. Capture the enhanced service's actual `_crawl_report` callbacks for sitemap, recursive and URL-level runs; test allowed, excluded and over-depth cases. Keep these offline checks in `$F` or the existing Watchlists preview suite. Confirm green against the legacy imports.
- [x] Require the Watchlists import inside the existing guarded try in `fetch_site_top_links`, not at module scope, and the service binding at module scope. Check AST placement in addition to the name checks. Verify red before migration.

- [x] Edit `$T/test_phase4_consumer_imports.py`. Define the filters module constant beside `LEGACY_MODULE`. In **both** existing entries for `$A` and `$S` replace the old helper exception with these two expectations, preserving all unrelated expectations:

```python
FILTERS_MODULE = "tldw_Server_API.app.core.Web_Scraping.filters"
```

```python
        FILTERS_MODULE: {"is_content_page"},
        LEGACY_MODULE: set(),
```

- [x] Delete the obsolete `REQUIRED_LEGACY_IMPORTS` mapping and its subset assertion. Retain the module alias check, all negative import assertions and positive canonical requirements. In the existing loop use:

```python
            if module == LEGACY_MODULE:
                assert actual_names <= expected_names, relative_path
            else:
                assert expected_names <= actual_names, relative_path
```

- [x] Run `python -m pytest -q "$T/test_phase4_consumer_imports.py"`. Expect the canonical-owner test to fail on the old import. If it passes, repair the test before migrating.
- [x] Change only the source of the helper import in `$A` (inside `fetch_site_top_links`, same try block) and `$S` (module scope). Keep import ordering consistent within each block:

```python
from tldw_Server_API.app.core.Web_Scraping.filters import is_content_page
```

- [x] Run `refresh` and the Task 4 suite. Confirm the two old consumer rows disappear from both files. Review any other deltas individually, including test imports and shifted lines. Do not expand the scanner. Inspect `git diff "$BASE" -- "$A" "$S"` for import-only changes: no alteration to early exits, tenant gates, HTML fallback, sitemap callbacks, depth checks or caps.

### Task 4: Verify each green checkpoint and close out

- [x] Run from the same shell before each commit. The existing Watchlists tests exercise the real function with test mode off. Keep provider and browser traffic offline.

```bash
python -m pytest -q "$F" "$I" "$T/test_phase4_consumer_imports.py" \
    "$T/test_filters_and_robots.py" "$T/test_phase4_article_compatibility.py" \
    "$T/test_phase4_article_orchestration.py" "$T/test_phase5_profile_contracts.py" \
    "$T/test_phase5_crawl_composition.py" "$T/test_phase5_adapter_outcomes.py" \
    tldw_Server_API/tests/Watchlists/test_source_validation_and_preview.py \
    tldw_Server_API/tests/WebSearch/test_phase6_compatibility.py \
    tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py::test_phase6_route_preserves_preflight_handoff \
    tldw_Server_API/tests/WebSearch/integration/test_websearch_endpoint.py::test_phase6_capture_failure_keeps_snippet
git diff --exit-code "$BASE" -- "$W/preflight" "$W/scraper_analyzers" "$W/orchestration" "$W/search" \
    tldw_Server_API/app/core/WebSearch tldw_Server_API/app/core/RAG
python -m bandit "$W/filters.py" "$W/Article_Extractor_Lib.py" "$A" "$S" "$F" "$T/test_phase4_consumer_imports.py"
```

Expect passing tests, no protected-source diff and no new security findings. Compare baseline findings by code, not shifted lines. Preserve preflight enabled/disabled behavior, advice precedence and optional payloads; never change analyzer logic or weaken assertions to make tests pass.

- [x] Record evidence via backlog-py. Set `RECORD` to the exact implementation task path. For Task 2 stage `git add -- "$W/filters.py" "$W/Article_Extractor_Lib.py" "$F" "$M" "$J" "$RECORD"`. For Task 3 stage `git add -- "$A" "$S" "$T/test_phase4_consumer_imports.py" "$M" "$J" "$RECORD"`. Then run:

```bash
refresh
git diff --exit-code -- "$M" "$J"
git diff --cached --check
git diff --cached --stat
python -m pre_commit run
```

- [x] Expect no regeneration drift, no unrelated paths and passing hooks. If formatting moves imports, regenerate and recheck before committing. Use `git commit -m "Move the content-page predicate beside its filters ($TASK)"` for Task 2 and `git commit -m "Use the canonical content-page filter in both consumers ($TASK)"` for Task 3.
- [x] Include any changed callback tests in Task 3 staging and Bandit. Compare inventory records by path, target, module, name and import kind: only the new test imports and two consumer removals are expected, plus verified line shifts. Review `git diff --name-status "$BASE" HEAD`. Require only the listed files. Record final results and independent review before publication. Keep any behavior changes, analyzer work or broad wrapper cleanup out of this PR.
