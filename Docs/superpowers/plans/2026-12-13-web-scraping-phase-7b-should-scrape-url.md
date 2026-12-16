# Web Scraping Phase 7B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move `should_scrape_url(url: str) -> bool` without changing which URLs pass or breaking old imports.

**Architecture:** Define the predicate beside `is_content_page` in `filters.py`. The article library imports the same object; neither predicate calls the other.

**Tech Stack:** Python, pytest, Ruff, Bandit, backlog-py, existing inventory generator.

**Spec:** [TASK-16438: approved Phase 7B design](../specs/2026-12-13-web-scraping-phase-7b-should-scrape-url-design.md)

**Completed:** TASK-16440. Both import orders and the 45 focused cases passed. The combined regression run passed 473 tests with one optional `curl-cffi` skip. Both predicates matched the original results across 5,406 inputs. Task and whole-branch reviews passed.

## Global Constraints

- Move the complete function unchanged, including its deprecation docstring. No warnings, normalization, shared patterns, factory, caching, new dependencies or modules.
- Preserve the fresh chain, path extension check first, then case-insensitive whole-URL substrings with exclusions winning.
- No changes to `is_content_page`, callers, crawl behavior, WebSearch, RAG or any pre-scrape analyzer code, configuration, advice precedence or results.
- ADR required: no. [ADR-105](../../ADR/105-web-scraping-crawl-and-process-local-job-ownership.md) still governs crawl ownership. No public contract change.

## Review Focus

1. A partial include such as `/blog` must not become a match.
2. Query and fragment includes count; an exclusion anywhere wins.
3. Extension checks must not hide a missing exclusion or silently allow unknown types.
4. Malformed URLs, empty values and non-string inputs retain their current outcomes.
5. Legacy imports must survive lint cleanup and both import orders, including keyword calls.

---

### Task 1: Move and verify the predicate as one reviewable change

**Roles:** The controller verifies dependencies and the baseline, creates the
implementation record, and supplies its ID and baseline SHA. One implementer
owns the test-first move, regeneration, checks, self-review and scoped commit.
A fresh reviewer checks the committed result against the spec (including
the original function and protected paths), then checks code quality, test
coverage and inventory changes separately. Return defects to the implementer
and recheck fixes. The controller verifies the final diff and checks, requests
an independent whole-branch review, then records the outcome and closes the task.

**Files:** From the repository root activate the project venv (`source .venv/bin/activate`, or the shared project venv in a worktree). Define the paths below in one shell. Modify only `A` and `F` in production, create test `T`, regenerate `J` and `M`, and update the implementation task. `I` and the existing tests are read-only.

```bash
python -c 'from importlib.metadata import version; import fsrs; assert version("fsrs") == "6.3.3"'
BASE=$(git rev-parse HEAD)
W=tldw_Server_API/app/core/Web_Scraping
A=$W/Article_Extractor_Lib.py
F=$W/filters.py
S=tldw_Server_API/tests/Web_Scraping
T=$S/test_phase7b_should_scrape_url.py
I=tldw_Server_API/tests/WebScraping/test_refactor_import_inventory.py
J=Docs/Design/web_scraping_refactor_import_inventory.json
M=Docs/Design/WebScraping_Refactor_Import_Inventory.md
regress() {
    python -m pytest -q --tb=short "$S/test_phase7a_content_page.py" \
        "$S/test_filters_and_robots.py" "$S/test_phase3_article_preflight_facade.py" \
        "$S/test_phase4_consumer_imports.py" "$S/test_phase4_article_compatibility.py" "$I" "$@"
}
```

**Interfaces:** Consume `ContentTypeFilter`, `FilterChain` and `URLPatternFilter` from `Web_Scraping.filters`. Produce one synchronous `should_scrape_url(url: str) -> bool` at both module paths, distinct from the Phase 7A default.

Stop on a missing or mismatched `fsrs` (already pinned in `pyproject.toml`).
Use a provisioned venv or prepend the existing verified dependency directory
to `PYTHONPATH` and repeat the check. Pass the same setup to every test and
fresh interpreter; do not change project dependencies or skip collection.

#### Stage 1: Characterize the original (Complete)

- [x] Start clean. Search `PYTHONPATH=tools/backlog-py/src python -m backlog_py --cwd . search should_scrape_url --plain`. Before edits find or create a separate implementation task linked to TASK-16438; set `TASK` and `RECORD` to its ID and exact file path. Record the baseline SHA and ADR assessment there.
- [x] Run `git grep -nE 'should_scrape_url|FilterChain|ContentTypeFilter|URLPatternFilter' -- tldw_Server_API`. Inspect aliases, dynamic lookups, patches and introspection. Stop for review if a caller depends on the old globals, defining module or raw annotations.
- [x] Run `regress` before creating the test. Require a clean baseline including inventory parity. Record `python -m bandit "$A" "$F"` and `python -m ruff check "$A" "$F"` for comparison. Planning baseline: 103 tests passed; both tools clean.
- [x] Create `$T` with literal expectations. Test the legacy path first; do not import the missing function by name during collection.

```python
from inspect import Parameter, signature
from typing import get_type_hints

import pytest

from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as legacy
from tldw_Server_API.app.core.Web_Scraping import filters

EXCLUSIONS = (
    "/tag/", "/category/", "/author/", "/search/", "/page/",
    "wp-content", "wp-includes", "wp-json", "wp-admin", "login",
    "register", "cart", "checkout", "account", ".jpg", ".png", ".gif", ".pdf", ".zip",
)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("/article/x", True), ("/post/y", True), ("/BLOG/story.html", True),
        ("/blog", False), ("/blogs/story", False), ("/blog/", True),
        ("/article", False), ("/post", False), ("/weblog/story", False),
        ("/myarticle/title", False), ("/posters/item", False), ("/docs/x", False),
        ("/news/story", False), ("/news/story?next=/post/item", True),
        ("/news/story#/article/item", True), ("/blog/story?next=login", False),
        ("https://LOGIN.example.org/post/x", False), ("/post/x#checkout", False),
        ("/blog/story.unknown", False), ("/blog/story.mp4", False),
        ("http://[broken/blog/x", True), ("", False), (None, False),
        ("/blog/story.html?next=home", True),
        *((f"/blog/story.html?next={pattern}", False) for pattern in EXCLUSIONS),
    ],
)
def test_selection(url: str | None, allowed: bool) -> None:
    assert legacy.should_scrape_url(url) is allowed


def test_non_string_failure() -> None:
    with pytest.raises(AttributeError):
        legacy.should_scrape_url(1)
```

- [x] Run `python -m pytest -q "$T"`. Expect 44 passes before production edits. Investigate mismatches; never derive expectations from the moved predicate.

#### Stage 2: Prove ownership, then move (Complete)

- [x] Append this test to `$T`. Use resolved hints because `filters.py` postpones annotation evaluation.

```python
@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_owner_and_legacy_exports() -> None:
    predicate = filters.should_scrape_url
    assert predicate.__module__ == filters.__name__
    assert legacy.should_scrape_url is predicate
    assert predicate is not filters.is_content_page
    assert legacy.ContentTypeFilter is filters.ContentTypeFilter
    assert legacy.FilterChain is filters.FilterChain
    assert legacy.URLPatternFilter is filters.URLPatternFilter
    params = signature(predicate).parameters
    assert list(params) == ["url"]
    assert params["url"].kind is Parameter.POSITIONAL_OR_KEYWORD
    assert params["url"].default is Parameter.empty
    assert get_type_hints(predicate) == {"url": str, "return": bool}
    assert legacy.should_scrape_url(url="/post/y") is True
    assert predicate(url="/news/story") is False
```

- [x] Run `python -m pytest -q "$T"`. Require exactly one failure: missing `filters.should_scrape_url` in the new test, not a collection error. Do not commit red.
- [x] Move the original definition verbatim into `$F` immediately after `is_content_page`. In `$A` remove the old definition and use explicit same-name exports:
  `ContentTypeFilter as ContentTypeFilter`, `FilterChain as FilterChain`, `URLPatternFilter as URLPatternFilter`, `should_scrape_url as should_scrape_url`. Keep `is_content_page` and its bindings unchanged. No wrapper, reverse import, lint suppression or new `__all__`.
- [x] Use separate imports from `tldw_Server_API.app.core.Web_Scraping.filters` for the four aliases and the existing unaliased `is_content_page`. Run `python -m ruff check --select I001,F401 "$A"`. Expect no findings: grouping all five triggers I001; dropping aliases triggers F401.
- [x] Run `python -m pytest -q "$T"`. Expect 45 passes. Identity ensures the characterization matrix exercises the canonical implementation. Inspect `git diff -- "$A" "$F"` for only the move and exports.
- [x] Run both commands in separate fresh interpreters. Each must exit zero.

```bash
python -c 'from tldw_Server_API.app.core.Web_Scraping import filters as f, Article_Extractor_Lib as a; assert a.should_scrape_url is f.should_scrape_url'
python -c 'from tldw_Server_API.app.core.Web_Scraping import Article_Extractor_Lib as a, filters as f; assert a.should_scrape_url is f.should_scrape_url'
```

#### Stage 3: Verify and commit (Complete)

- [x] Run `python -m ruff format "$T"`, then `python -m ruff check "$A" "$F" "$T"` and `python -m ruff format --check "$T"`. Expect clean results. Format only the new file before regenerating inventories.
- [x] Run `python Helper_Scripts/web_scraping_refactor_inventory.py --root . --json "$J" --markdown "$M"`. Inspect `git diff -- "$J" "$M"`. Expect one new legacy import from `$T` in both outputs. Verify any shifted lines against source. Reject unrelated changes; the scanner does not track `filters.py`.
- [x] Run `regress "$T"`. Require all tests green, including regenerated inventory equality, Phase 7A's bound default and consumers, and preflight routing and result projection.
- [x] Run `python -m bandit "$A" "$F" "$T"`. Require no new production findings. Inspect test assertions (B101) separately; no suppressions. Address any other new findings before proceeding.
- [x] Record checks and self-review in `$RECORD` via backlog-py. Stage and review the paths and production diff against `$BASE`. Only the two production files, new test, two generated inventories and implementation record may change. Stop on any other path, including analyzer files.

```bash
git add -- "$A" "$F" "$T" "$J" "$M" "$RECORD"
git status --short
git diff --cached --check
git diff --cached --name-status "$BASE"
git diff --cached "$BASE" -- tldw_Server_API/app
```

- [x] Commit after all checks and self-review pass, then hand off for independent review:

```bash
git commit -m "Move should_scrape_url beside its filters without breaking legacy imports ($TASK)" -- "$A" "$F" "$T" "$J" "$M" "$RECORD"
```
