"""Exercise live routing configuration across both article entry points."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Web_Scraping import scraper_router
from tldw_Server_API.app.core.Web_Scraping.enhanced_web_scraping import EnhancedWebScraper
from tldw_Server_API.app.core.Web_Scraping.orchestration import article

pytestmark = pytest.mark.unit
URL = "https://example.com/news/1"
RULES = """
domains:
  example.com:
    url_patterns: ['/news/']
    backend: httpx
    schema: {path: [original]}
"""


@pytest.fixture
def rules_file(tmp_path: Path) -> Path:
    """Give each case its own routing file and revision history."""
    path = tmp_path / "rules.yaml"
    path.write_text(RULES, encoding="utf-8")
    return path


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Count actual parses after test setup."""
    loader = Mock(wraps=scraper_router.yaml.safe_load)
    monkeypatch.setattr(scraper_router.yaml, "safe_load", loader)
    return loader


def test_both_scrapers_share_routers_until_atomic_replacement(
    rules_file: Path, loads: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"custom_scrapers_yaml_path": str(rules_file)}
    enhanced = EnhancedWebScraper(config)
    resolve = article._build_default_dependencies(None).resolve_plan
    builds = 0
    init = scraper_router.ScraperRouter.__init__

    def count_build(*args: Any, **kwargs: Any) -> None:
        nonlocal builds
        builds += 1
        init(*args, **kwargs)

    monkeypatch.setattr(scraper_router.ScraperRouter, "__init__", count_build)
    for backend in ("httpx", "auto"):
        if backend == "auto":
            replacement = rules_file.with_suffix(".tmp")
            replacement.write_text(RULES.replace("/news/", "/arts/"), encoding="utf-8")
            stamp = rules_file.stat().st_mtime_ns
            os.utime(replacement, ns=(stamp, stamp))
            replacement.replace(rules_file)
        for index in range(4):
            url = f"https://example.com/news/{index}"
            assert resolve(url, {"web_scraper": config}).backend == backend
            assert enhanced._resolve_scrape_plan(url)[1] == backend
    assert resolve("https://example.com/arts/1", {"web_scraper": config}).backend == "httpx"
    assert (loads.call_count, builds) == (2, 2)


def test_each_plan_keeps_its_own_overrides_and_nested_values(
    rules_file: Path, loads: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"custom_scrapers_yaml_path": str(rules_file)}
    enhanced = EnhancedWebScraper(config)
    resolve = article._build_default_dependencies(None).resolve_plan
    modes = []

    def pick(mode: str, *, domain: str) -> str:
        modes.append(mode)
        return "chrome_120_win"

    monkeypatch.setattr(scraper_router, "pick_ua_profile", pick)
    first = enhanced._resolve_scrape_plan(URL)[0]
    assert first.schema_rules is not None
    first.schema_rules["path"].append("modified")
    alternate = dict(config, web_scraper_ua_mode="rotate", web_scraper_respect_robots="false")
    assert resolve(URL, {"web_scraper": alternate}).respect_robots is False
    fresh = enhanced._resolve_scrape_plan(URL)[0]
    assert fresh.respect_robots is True
    assert fresh.schema_rules == {"path": ["original"]}
    assert modes == ["fixed", "rotate", "fixed"]
    assert loads.call_count == 1


def test_paths_and_failed_reloads_never_reuse_stale_rules(rules_file: Path) -> None:
    config = {"custom_scrapers_yaml_path": str(rules_file)}
    enhanced = EnhancedWebScraper(config)
    resolve = article._build_default_dependencies(None).resolve_plan
    other = rules_file.with_name("other.yaml")
    other.write_text(RULES.replace("httpx", "curl"), encoding="utf-8")
    assert enhanced._resolve_scrape_plan(URL)[1] == "httpx"
    assert resolve(URL, {"web_scraper": {"custom_scrapers_yaml_path": str(other)}}).backend == "curl"
    rules_file.write_text("domains: [", encoding="utf-8")
    with pytest.raises(scraper_router.yaml.YAMLError):
        enhanced._resolve_scrape_plan(URL)
    with pytest.raises(scraper_router.yaml.YAMLError):
        resolve(URL, {"web_scraper": config})
    rules_file.unlink()
    assert enhanced._resolve_scrape_plan(URL)[1] == "auto"
    assert resolve(URL, {"web_scraper": config}).backend == "auto"
    rules_file.write_text(RULES.replace("httpx", "curl"), encoding="utf-8")
    assert resolve(URL, {"web_scraper": config}).backend == "curl"


def test_concurrent_first_requests_parse_once(rules_file: Path, loads: Mock) -> None:
    enhanced = EnhancedWebScraper({"custom_scrapers_yaml_path": str(rules_file)})
    barrier = Barrier(8, timeout=5)

    def resolve(index: int) -> str:
        barrier.wait()
        return enhanced._resolve_scrape_plan(f"{URL}/{index}")[1]

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(resolve, range(8))) == ["httpx"] * 8
    assert loads.call_count == 1


def test_path_object_and_string_share_a_revision_until_in_place_edit(rules_file: Path, loads: Mock) -> None:
    enhanced = EnhancedWebScraper({"custom_scrapers_yaml_path": rules_file})
    resolve = article._build_default_dependencies(None).resolve_plan
    config = {"web_scraper": {"custom_scrapers_yaml_path": str(rules_file)}}
    assert enhanced._resolve_scrape_plan(URL)[1] == "httpx"
    assert resolve(URL, config).backend == "httpx"
    stamp = rules_file.stat().st_mtime_ns + 1_000_000_000
    rules_file.write_text(RULES.replace("/news/", "/arts/"), encoding="utf-8")
    os.utime(rules_file, ns=(stamp, stamp))
    assert resolve(URL, config).backend == "auto"
    assert enhanced._resolve_scrape_plan(URL)[1] == "auto"
    assert loads.call_count == 2
