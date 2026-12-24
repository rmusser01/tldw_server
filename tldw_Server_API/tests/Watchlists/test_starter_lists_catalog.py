from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from loguru import logger

from tldw_Server_API.app.core.Watchlists.source_validation import SourceValidationError
from tldw_Server_API.app.core.Watchlists.starter_lists import (
    ALLOWED_CONTENT_MODES,
    ALLOWED_STARTER_DOMAINS,
    ALLOWED_STARTER_ICONS,
    ALLOWED_STARTER_SCHEDULES,
    ALLOWED_STARTER_SOURCE_TYPES,
    MAX_CATALOG_BYTES,
    MAX_FEEDS_PER_PACK,
    MAX_PACKS,
    STARTER_LISTS_ENV_VAR,
    StarterListsCatalog,
    StarterListsUnavailableError,
    clear_starter_lists_cache,
    filter_and_annotate_starter_packs,
    get_starter_pack_by_id,
    load_starter_lists_catalog,
    normalize_starter_url,
)


def _sample_feed(idx: int = 1, *, url: str | None = None, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": f"Feed {idx}",
        "url": url or f"https://example.com/feed-{idx}.xml",
        "source_type": "rss",
        "description": f"Description for feed {idx}",
        "region": "Global",
        "language": "en",
        "tags": ["news", f"tag-{idx}"],
        "paywall_free": True,
        "content_mode": "summary",
        "last_verified_at": "2026-12-07",
    }
    data.update(overrides)
    return data


def _sample_pack(pack_id: str = "custom-pack", *, feeds: list[dict[str, Any]] | None = None, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": pack_id,
        "name": f"Pack {pack_id}",
        "description": f"Description for {pack_id}",
        "domain": "news",
        "default_objective": f"Monitor {pack_id}",
        "tags": ["news", pack_id],
        "recommended_schedule": "daily",
        "icon": "globe",
        "feeds": feeds if feeds is not None else [_sample_feed(1)],
    }
    data.update(overrides)
    return data


def _write_catalog(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def _reset_starter_lists_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(STARTER_LISTS_ENV_VAR, raising=False)
    clear_starter_lists_cache()
    yield
    clear_starter_lists_cache()


@pytest.mark.unit
def test_shipped_catalog_loads_and_meets_schema_contracts() -> None:
    catalog = load_starter_lists_catalog()

    assert catalog.schema_version == 1
    assert catalog.extends_default is False
    assert 1 <= len(catalog.packs) <= MAX_PACKS

    expected_pack_ids = {
        "world-news",
        "tech-ai",
        "science-research",
        "cybersecurity-osint",
        "business-economics",
        "policy-geopolitics",
        "open-source-engineering",
    }
    actual_pack_ids = [pack.id for pack in catalog.packs]
    assert len(actual_pack_ids) == len(set(actual_pack_ids))
    assert set(actual_pack_ids) == expected_pack_ids

    for pack in catalog.packs:
        assert pack.domain in ALLOWED_STARTER_DOMAINS
        assert pack.icon in ALLOWED_STARTER_ICONS
        assert pack.recommended_schedule in ALLOWED_STARTER_SCHEDULES
        assert pack.default_objective.strip()
        assert 5 <= len(pack.feeds) <= MAX_FEEDS_PER_PACK

        normalized_urls: set[str] = set()
        for feed in pack.feeds:
            assert feed.source_type in ALLOWED_STARTER_SOURCE_TYPES
            assert feed.content_mode in ALLOWED_CONTENT_MODES
            assert feed.url.startswith(("http://", "https://"))
            assert feed.paywall_free is True
            assert feed.last_verified_at == "2026-12-07"
            norm = normalize_starter_url(feed.url)
            assert norm not in normalized_urls, f"Duplicate normalized URL in {pack.id}: {norm}"
            normalized_urls.add(norm)


@pytest.mark.unit
def test_normalize_starter_url_variants() -> None:
    assert normalize_starter_url("  HTTPS://Example.COM/Feed/Path/ ") == "https://example.com/Feed/Path"
    assert normalize_starter_url("http://EXAMPLE.COM:80/rss/") == "http://example.com/rss"
    assert normalize_starter_url("https://EXAMPLE.COM:443/rss/") == "https://example.com/rss"
    assert normalize_starter_url("https://Example.COM:8443/rss/") == "https://example.com:8443/rss"
    assert normalize_starter_url("http://127.0.0.1:8080/feed/") == "http://127.0.0.1:8080/feed"
    assert normalize_starter_url("https://[2001:DB8::1]:443/feed/") == "https://[2001:db8::1]/feed"
    assert normalize_starter_url("http://[::1]:8080/rss/") == "http://[::1]:8080/rss"

    root_no_slash = normalize_starter_url("https://example.com")
    root_with_slash = normalize_starter_url("https://EXAMPLE.COM:443/")
    root_multi_slash = normalize_starter_url("https://example.com///#frag")
    assert root_no_slash == root_with_slash == root_multi_slash

    yt = "  https://www.youtube.com/feeds/videos.xml?channel_id=UC123#section  "
    assert normalize_starter_url(yt) == "https://www.youtube.com/feeds/videos.xml?channel_id=UC123"
    query = "https://news.example.org/search?q=ai+agents&sort=latest#top"
    assert normalize_starter_url(query) == "https://news.example.org/search?q=ai+agents&sort=latest"


@pytest.mark.unit
def test_normalize_starter_url_rejects_invalid() -> None:
    for bad in (
        "",
        "   ",
        "ftp://example.com/feed.xml",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "not-a-url",
        "https:///no-host",
        "https://example.com:99999/feed",
        "https://example.com:abc/feed",
    ):
        with pytest.raises(SourceValidationError):
            normalize_starter_url(bad)


@pytest.mark.unit
def test_override_replace_mode_absolute_and_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_abs = _write_catalog(
        tmp_path / "custom.yaml",
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("only-custom")]},
    )
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(custom_abs))
    catalog = load_starter_lists_catalog()
    assert [p.id for p in catalog.packs] == ["only-custom"]

    # Relative override path resolves against get_project_root()
    fake_root = tmp_path / "project_root"
    rel_file = Path("configs") / "starter.yaml"
    _write_catalog(
        fake_root / rel_file,
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("relative-custom")]},
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.starter_lists.get_project_root", lambda: str(fake_root))
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(rel_file))
    rel_catalog = load_starter_lists_catalog()
    assert [p.id for p in rel_catalog.packs] == ["relative-custom"]


@pytest.mark.unit
def test_override_extends_default_replaces_in_place_and_appends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_catalog = load_starter_lists_catalog()
    default_ids = [p.id for p in default_catalog.packs]
    world_idx = default_ids.index("world-news")

    override_file = _write_catalog(
        tmp_path / "extend.yaml",
        {
            "schema_version": 1,
            "extends_default": True,
            "packs": [
                _sample_pack(
                    "world-news",
                    name="Custom World News",
                    feeds=[_sample_feed(1, url="https://example.org/world-custom.xml")],
                ),
                _sample_pack(
                    "local-ham-radio",
                    domain="culture",
                    icon="radio",
                    recommended_schedule="hourly",
                    feeds=[_sample_feed(2, url="https://example.org/radio.xml")],
                ),
            ],
        },
    )
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(override_file))
    merged = load_starter_lists_catalog()

    merged_ids = [p.id for p in merged.packs]
    assert merged_ids == [*default_ids, "local-ham-radio"]
    assert merged.packs[world_idx].name == "Custom World News"
    assert [f.url for f in merged.packs[world_idx].feeds] == ["https://example.org/world-custom.xml"]
    assert merged.packs[-1].id == "local-ham-radio"


@pytest.mark.unit
def test_override_extends_default_rejects_exceeding_max_packs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default_catalog = load_starter_lists_catalog()
    extra_needed = MAX_PACKS - len(default_catalog.packs) + 1
    extra_packs = [_sample_pack(f"extra-pack-{i}") for i in range(extra_needed)]

    override_file = _write_catalog(
        tmp_path / "too-many-merged.yaml",
        {"schema_version": 1, "extends_default": True, "packs": extra_packs},
    )
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(override_file))
    with pytest.raises(StarterListsUnavailableError, match="starter_lists_unavailable"):
        load_starter_lists_catalog()


@pytest.mark.unit
def test_mtime_cache_hits_and_invalidates_on_edit_and_default_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_root = tmp_path / "repo"
    default_path = _write_catalog(
        fake_root / "tldw_Server_API" / "Config_Files" / "watchlist_starter_lists.yaml",
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("base-one")]},
    )
    override_path = _write_catalog(
        tmp_path / "override.yaml",
        {"schema_version": 1, "extends_default": True, "packs": [_sample_pack("override-one")]},
    )
    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.starter_lists.get_project_root", lambda: str(fake_root))
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(override_path))

    parse_calls = 0
    real_safe_load = yaml.safe_load

    def _counting_safe_load(stream: Any) -> Any:
        nonlocal parse_calls
        parse_calls += 1
        return real_safe_load(stream)

    monkeypatch.setattr("tldw_Server_API.app.core.Watchlists.starter_lists.yaml.safe_load", _counting_safe_load)

    first = load_starter_lists_catalog()
    assert [p.id for p in first.packs] == ["base-one", "override-one"]
    assert parse_calls == 2  # override + default

    # Second load with unchanged mtimes uses cache
    second = load_starter_lists_catalog()
    assert second is first
    assert parse_calls == 2

    # Bump override file with new content and explicit future mtime
    _write_catalog(
        override_path,
        {"schema_version": 1, "extends_default": True, "packs": [_sample_pack("override-two")]},
    )
    st_override = override_path.stat()
    os.utime(override_path, ns=(st_override.st_atime_ns, st_override.st_mtime_ns + 1_000_000_000))

    third = load_starter_lists_catalog()
    assert [p.id for p in third.packs] == ["base-one", "override-two"]
    assert parse_calls == 4

    # Edit default file too — merged cache must invalidate against default mtime as well
    _write_catalog(
        default_path,
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("base-two")]},
    )
    st_default = default_path.stat()
    os.utime(default_path, ns=(st_default.st_atime_ns, st_default.st_mtime_ns + 1_000_000_000))

    fourth = load_starter_lists_catalog()
    assert [p.id for p in fourth.packs] == ["base-two", "override-two"]
    assert parse_calls == 6

    # force_reload bypasses cache even without mtime change
    fifth = load_starter_lists_catalog(force_reload=True)
    assert [p.id for p in fifth.packs] == ["base-two", "override-two"]
    assert parse_calls == 8


@pytest.mark.unit
def test_concurrent_loads_are_thread_safe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override_path = _write_catalog(
        tmp_path / "concurrent.yaml",
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("threaded")]},
    )
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(override_path))

    results: list[list[str]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def _worker() -> None:
        try:
            barrier.wait(timeout=5)
            cat = load_starter_lists_catalog()
            results.append([p.id for p in cat.packs])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors
    assert results == [["threaded"]] * 8


@pytest.mark.unit
@pytest.mark.parametrize(
    "case_name, writer",
    [
        ("missing_file", lambda p: p / "does-not-exist.yaml"),
        ("directory_path", lambda p: (p / "dir").mkdir() or (p / "dir")),
        (
            "oversize_file",
            lambda p: (p / "big.yaml").write_bytes(b"a" * (MAX_CATALOG_BYTES + 1)) and (p / "big.yaml"),
        ),
        (
            "invalid_utf8",
            lambda p: (p / "badutf8.yaml").write_bytes(b"\xff\xfe\x00\x00") and (p / "badutf8.yaml"),
        ),
        (
            "invalid_yaml_syntax",
            lambda p: (p / "badyaml.yaml").write_text("schema_version: [unclosed\n", encoding="utf-8")
            and (p / "badyaml.yaml"),
        ),
        (
            "top_level_list",
            lambda p: (p / "list.yaml").write_text("- item1\n- item2\n", encoding="utf-8") and (p / "list.yaml"),
        ),
        (
            "extra_top_level_field",
            lambda p: _write_catalog(
                p / "extra.yaml",
                {"schema_version": 1, "unknown": True, "packs": [_sample_pack()]},
            ),
        ),
        (
            "wrong_schema_version",
            lambda p: _write_catalog(
                p / "v2.yaml",
                {"schema_version": 2, "packs": [_sample_pack()]},
            ),
        ),
        (
            "too_many_packs",
            lambda p: _write_catalog(
                p / "many_packs.yaml",
                {"schema_version": 1, "packs": [_sample_pack(f"pack-{i}") for i in range(MAX_PACKS + 1)]},
            ),
        ),
        (
            "empty_feeds",
            lambda p: _write_catalog(
                p / "empty_feeds.yaml",
                {"schema_version": 1, "packs": [_sample_pack(feeds=[])]},
            ),
        ),
        (
            "too_many_feeds",
            lambda p: _write_catalog(
                p / "many_feeds.yaml",
                {
                    "schema_version": 1,
                    "packs": [_sample_pack(feeds=[_sample_feed(i) for i in range(MAX_FEEDS_PER_PACK + 1)])],
                },
            ),
        ),
        (
            "duplicate_pack_id",
            lambda p: _write_catalog(
                p / "dup_pack.yaml",
                {"schema_version": 1, "packs": [_sample_pack("dup"), _sample_pack("dup")]},
            ),
        ),
        (
            "duplicate_normalized_feed_url",
            lambda p: _write_catalog(
                p / "dup_url.yaml",
                {
                    "schema_version": 1,
                    "packs": [
                        _sample_pack(
                            feeds=[
                                _sample_feed(1, url="https://EXAMPLE.com:443/rss/"),
                                _sample_feed(2, url="https://example.com/rss#section"),
                            ]
                        )
                    ],
                },
            ),
        ),
        (
            "unsafe_url_scheme",
            lambda p: _write_catalog(
                p / "bad_scheme.yaml",
                {"schema_version": 1, "packs": [_sample_pack(feeds=[_sample_feed(1, url="file:///etc/passwd")])]},
            ),
        ),
        (
            "invalid_domain",
            lambda p: _write_catalog(
                p / "bad_domain.yaml",
                {"schema_version": 1, "packs": [_sample_pack(domain="finance")]},
            ),
        ),
        (
            "invalid_icon",
            lambda p: _write_catalog(
                p / "bad_icon.yaml",
                {"schema_version": 1, "packs": [_sample_pack(icon="skull")]},
            ),
        ),
        (
            "invalid_schedule",
            lambda p: _write_catalog(
                p / "bad_sched.yaml",
                {"schema_version": 1, "packs": [_sample_pack(recommended_schedule="weekly")]},
            ),
        ),
        (
            "invalid_pack_slug",
            lambda p: _write_catalog(
                p / "bad_slug.yaml",
                {"schema_version": 1, "packs": [_sample_pack("Bad Slug!")]},
            ),
        ),
        (
            "invalid_last_verified_at",
            lambda p: _write_catalog(
                p / "bad_date.yaml",
                {
                    "schema_version": 1,
                    "packs": [_sample_pack(feeds=[_sample_feed(1, last_verified_at="2026-13-45")])],
                },
            ),
        ),
        (
            "too_many_feed_tags",
            lambda p: _write_catalog(
                p / "many_tags.yaml",
                {
                    "schema_version": 1,
                    "packs": [_sample_pack(feeds=[_sample_feed(1, tags=[f"t{i}" for i in range(25)])])],
                },
            ),
        ),
    ],
)
def test_invalid_catalog_raises_unavailable_error(
    case_name: str,
    writer: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = writer(tmp_path)
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(target))
    with pytest.raises(StarterListsUnavailableError, match="starter_lists_unavailable"):
        load_starter_lists_catalog()


@pytest.mark.unit
def test_error_logs_are_sanitized_without_raw_file_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_sentinel = "SUPER_SECRET_TOKEN_999"
    bad_file = tmp_path / "secret_bad.yaml"
    bad_file.write_text(f"schema_version: 1\npacks:\n  - id: '{secret_sentinel}'\n", encoding="utf-8")
    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(bad_file))

    captured: list[str] = []
    sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
    try:
        with pytest.raises(StarterListsUnavailableError) as exc_info:
            load_starter_lists_catalog()
    finally:
        logger.remove(sink_id)

    assert secret_sentinel not in str(exc_info.value)
    assert all(secret_sentinel not in line for line in captured)


@pytest.mark.unit
def test_get_starter_pack_by_id_and_filter_and_annotate_zero_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_network(*_args: Any, **_kwargs: Any) -> None:  # pragma: no cover
        raise AssertionError("Starter list catalog query attempted network I/O!")

    # Keep the socket class itself: Windows' event loop needs it to notice finished threads.
    monkeypatch.setattr(socket.socket, "connect", _fail_network)
    monkeypatch.setattr(socket, "getaddrinfo", _fail_network)
    monkeypatch.setattr(socket, "create_connection", _fail_network)

    catalog = load_starter_lists_catalog()

    assert get_starter_pack_by_id(catalog, "tech-ai") is not None
    assert get_starter_pack_by_id(catalog, "missing-pack") is None

    # Domain filter
    cti_packs = filter_and_annotate_starter_packs(catalog, domain="cti_osint")
    assert [p["id"] for p in cti_packs] == ["cybersecurity-osint"]
    assert filter_and_annotate_starter_packs(catalog, domain="sports") == []

    # Substring query filter (case-insensitive) across pack and feed metadata
    arxiv_packs = filter_and_annotate_starter_packs(catalog, q="ARXIV")
    assert {p["id"] for p in arxiv_packs} == {"tech-ai", "science-research"}

    # Annotation normalization + invalid legacy user URL tolerance
    annotated = filter_and_annotate_starter_packs(
        catalog,
        domain="news",
        q="world",
        all_user_urls=[
            "HTTPS://FEEDS.BBCI.CO.UK:443/news/world/rss.xml#frag",
            "https://www.theguardian.com/world/rss/",
            "not-a-valid-legacy-url",
            "ftp://legacy.example.com/feed",
        ],
        watchlist_urls=[
            "https://feeds.bbci.co.uk/news/world/rss.xml/",
        ],
    )
    world_pack = next(p for p in annotated if p["id"] == "world-news")
    assert world_pack["feed_count"] == len(world_pack["feeds"])
    assert world_pack["subscribed_count"] == 2
    assert world_pack["in_watchlist_count"] == 1

    bbc = next(f for f in world_pack["feeds"] if "feeds.bbci.co.uk" in f["url"])
    guardian = next(f for f in world_pack["feeds"] if "theguardian.com" in f["url"])
    npr = next(f for f in world_pack["feeds"] if "feeds.npr.org" in f["url"])
    assert bbc["already_subscribed"] is True
    assert bbc["already_in_watchlist"] is True
    assert guardian["already_subscribed"] is True
    assert guardian["already_in_watchlist"] is False
    assert npr["already_subscribed"] is False
    assert npr["already_in_watchlist"] is False


@pytest.mark.unit
def test_verifier_cli_reports_and_exits_based_on_feed_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from Helper_Scripts import verify_watchlist_starter_lists as verifier

    catalog_file = _write_catalog(
        tmp_path / "verify.yaml",
        {
            "schema_version": 1,
            "extends_default": False,
            "packs": [
                _sample_pack(
                    "good-pack",
                    feeds=[
                        _sample_feed(1, name="Good Feed", url="https://good.example.com/rss.xml"),
                    ],
                ),
                _sample_pack(
                    "bad-pack",
                    feeds=[
                        _sample_feed(2, name="Empty Feed", url="https://empty.example.com/rss.xml"),
                        _sample_feed(3, name="Broken Feed", url="https://broken.example.com/rss.xml"),
                    ],
                ),
            ],
        },
    )

    async def _fake_fetch(url: str, *, timeout: float = 15.0, tenant_id: str = "default", **_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(0)
        if "good.example.com" in url:
            return {"status": 200, "items": [{"title": "Story 1"}], "feed_title": "Good Title"}
        if "empty.example.com" in url:
            return {"status": 200, "items": [], "feed_title": "Empty Title"}
        return {"status": 502, "items": [], "error": "Invalid RSS/Atom XML"}

    monkeypatch.setattr(verifier, "fetch_rss_feed", _fake_fetch)

    exit_ok = verifier.main(["--file", str(catalog_file), "--pack", "good-pack", "--json"])
    assert exit_ok == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["passed"] == 1
    assert ok_payload["failed"] == 0
    assert ok_payload["results"][0]["feed_title"] == "Good Title"
    assert ok_payload["results"][0]["item_count"] == 1

    exit_fail = verifier.main(["--file", str(catalog_file), "--json"])
    assert exit_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["passed"] == 1
    assert fail_payload["failed"] == 2

    # Human-readable table mode
    exit_table = verifier.main(["--file", str(catalog_file), "--pack", "good-pack"])
    assert exit_table == 0
    table_out = capsys.readouterr().out
    assert "Good Title" in table_out
    assert "Summary: total=1 passed=1 failed=0" in table_out

    # Invalid arguments / missing pack / missing catalog file return exit code 2
    assert verifier.main(["--file", str(catalog_file), "--pack", "does-not-exist"]) == 2
    assert verifier.main(["--file", str(tmp_path / "missing.yaml")]) == 2
    assert verifier.main(["--concurrency", "0"]) == 2
    assert verifier.main(["--timeout", "0"]) == 2
    assert verifier.main(["--timeout", "nan"]) == 2
    assert verifier.main(["--timeout", "inf"]) == 2
    capsys.readouterr()


@pytest.mark.unit
def test_verifier_cli_handles_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from Helper_Scripts import verify_watchlist_starter_lists as verifier

    catalog_file = _write_catalog(
        tmp_path / "timeout.yaml",
        {
            "schema_version": 1,
            "extends_default": False,
            "packs": [
                _sample_pack("slow-pack", feeds=[_sample_feed(1, url="https://slow.example.com/rss.xml")]),
            ],
        },
    )

    async def _slow_fetch(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        await asyncio.sleep(1.0)
        return {"status": 200, "items": [{"title": "late"}]}

    monkeypatch.setattr(verifier, "fetch_rss_feed", _slow_fetch)
    exit_code = verifier.main(["--file", str(catalog_file), "--timeout", "0.01", "--json"])
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["failed"] == 1
    assert payload["results"][0]["status"] == 504
    assert "Timed out" in payload["results"][0]["error"]


@pytest.mark.unit
def test_runtime_env_switch_bypasses_previous_cache_without_manual_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_a = _write_catalog(
        tmp_path / "a.yaml",
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("pack-a")]},
    )
    file_b = _write_catalog(
        tmp_path / "b.yaml",
        {"schema_version": 1, "extends_default": False, "packs": [_sample_pack("pack-b")]},
    )

    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(file_a))
    assert [p.id for p in load_starter_lists_catalog().packs] == ["pack-a"]

    monkeypatch.setenv(STARTER_LISTS_ENV_VAR, str(file_b))
    assert [p.id for p in load_starter_lists_catalog().packs] == ["pack-b"]

    monkeypatch.delenv(STARTER_LISTS_ENV_VAR)
    assert len(load_starter_lists_catalog().packs) == 7


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pack_tags", "feed_tags"),
    [(["Straße"], ["news"]), (["news"], ["Straße"])],
    ids=["pack-tag", "feed-tag"],
)
def test_tag_search_casefolds_both_sides(pack_tags: list[str], feed_tags: list[str]) -> None:
    catalog = StarterListsCatalog.model_validate(
        {
            "schema_version": 1,
            "packs": [_sample_pack("tagged", tags=pack_tags, feeds=[_sample_feed(1, tags=feed_tags)])],
        }
    )
    assert [p["id"] for p in filter_and_annotate_starter_packs(catalog, q="STRASSE")] == ["tagged"]
