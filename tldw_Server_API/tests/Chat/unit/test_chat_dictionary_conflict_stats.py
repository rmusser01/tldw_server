"""Bounded conflict analysis and statistics with real dictionary entries."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries as api
from tldw_Server_API.app.core.Character_Chat import regex_safety
from tldw_Server_API.app.core.Character_Chat.chat_dictionary import ChatDictionaryService
from tldw_Server_API.app.core.Character_Chat.constants import MAX_REGEX_MATCH_TIME_MS
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def catalog(request: pytest.FixtureRequest, tmp_path: Path) -> ChatDictionaryService:
    backend = request.getfixturevalue("pg_restricted_backend") if request.param == "postgres" else None
    db = CharactersRAGDB(str(tmp_path / "stats.db"), client_id="1", backend=backend)
    request.addfinalizer(db.close_all_connections)
    return ChatDictionaryService(db)


@pytest.mark.asyncio
@pytest.mark.parametrize(("size", "scanned", "complete"), [(12, 66, True), (100, 2400, False)])
async def test_count_precedes_example_limit(catalog, size, scanned, complete):
    parent = catalog.create_dictionary("Identical")
    for _ in range(size):
        catalog.add_entry(parent, "word", "replacement", record_snapshot=False)
    stats = await api.get_dictionary_statistics(parent, db=catalog.db)
    assert stats.pattern_conflict_count == scanned
    assert stats.pattern_conflict_pairs_inspected == scanned
    assert stats.pattern_conflict_scan_complete is complete
    assert len(stats.pattern_conflicts) == 50
    assert len({(pair.entry_id_a, pair.entry_id_b) for pair in stats.pattern_conflicts}) == 50


def add_rules(catalog):
    parent = catalog.create_dictionary("Mixed")
    for literal in ("KCl", "KCl solution"):
        catalog.add_entry(parent, literal, "replacement")
    for pattern in ("/kcl/i", "/kcl/i", "kc.*"):
        catalog.add_entry(parent, pattern, "replacement", type="regex")
    return parent


@pytest.mark.asyncio
async def test_compiles_once_and_limits_each_match(catalog, monkeypatch):
    parent = add_rules(catalog)
    compiler = regex_safety.safe_compile_regex
    compiled, calls = [], []

    class Observed:
        def __init__(self, pattern, flags):
            self.rule = compiler(pattern, flags)
            compiled.append((pattern, flags))

        def search(self, value, *, timeout):
            calls.append(("search", timeout))
            return self.rule.search(value, timeout=timeout)

        def fullmatch(self, value, *, timeout):
            calls.append(("fullmatch", timeout))
            return self.rule.fullmatch(value, timeout=timeout)

    monkeypatch.setattr(regex_safety, "safe_compile_regex", Observed)
    stats = await api.get_dictionary_statistics(parent, db=catalog.db)
    assert sorted(rule for rule, _ in compiled) == ["kc.*", "kcl"]
    assert {kind for kind, _ in calls} == {"search", "fullmatch"}
    assert all(0 < seconds <= MAX_REGEX_MATCH_TIME_MS / 1000 for _, seconds in calls)
    assert stats.pattern_conflict_scan_complete
    severity = [pair.severity for pair in stats.pattern_conflicts]
    assert severity == sorted(severity, key=["high", "medium", "low"].index)
    assert set(severity) == {"high", "medium", "low"}


@pytest.mark.asyncio
async def test_timeout_is_inconclusive(catalog, monkeypatch):
    parent = add_rules(catalog)

    class Exhausted:
        def search(self, value, *, timeout):
            raise TimeoutError

    monkeypatch.setattr(regex_safety, "safe_compile_regex", lambda *args: Exhausted())
    stats = await api.get_dictionary_statistics(parent, db=catalog.db)
    assert not stats.pattern_conflict_scan_complete
    assert all(pair.conflict_type != "literal-regex" for pair in stats.pattern_conflicts)


@pytest.mark.asyncio
async def test_cancelled_scan_releases_worker_without_blocking_another_request(catalog, monkeypatch):
    parent = add_rules(catalog)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    class Blocking:
        def search(self, value, *, timeout):
            calls.append(value)
            started.set()
            release.wait(2)
            finished.set()
            return None

    monkeypatch.setattr(regex_safety, "safe_compile_regex", lambda *args: Blocking())
    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_chacha_db_for_user] = lambda: catalog.db

    @app.get("/ping")
    async def ping():
        return {"ok": True}

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        request = asyncio.create_task(client.get(f"/dictionaries/{parent}/statistics"))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            response = await asyncio.wait_for(client.get("/ping"), 1)
            assert response.json() == {"ok": True}
            assert not finished.is_set()
            request.cancel()
            with pytest.raises(asyncio.CancelledError):
                await request
        finally:
            release.set()
            if not request.done():
                await request

    assert await asyncio.to_thread(finished.wait, 1)
    assert len(calls) == 1


def test_deadline_covers_full_match_and_later_pairs(monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import dictionary_conflicts

    elapsed = 0.0
    calls = []

    class Metered:
        def search(self, value, *, timeout):
            nonlocal elapsed
            calls.append(timeout)
            elapsed += 0.04
            return True

        def fullmatch(self, value, *, timeout):
            nonlocal elapsed
            calls.append(timeout)
            elapsed = 0.05
            return True

    monkeypatch.setattr(regex_safety, "safe_compile_regex", lambda *args: Metered())
    monkeypatch.setattr(dictionary_conflicts, "monotonic", lambda: elapsed)
    entries = [
        {"id": 1, "type": "regex", "pattern": "word"},
        {"id": 2, "type": "literal", "pattern": "word"},
        {"id": 3, "type": "literal", "pattern": "other"},
    ]
    result = dictionary_conflicts.analyze_pattern_conflicts(entries, budget_seconds=0.05)
    assert calls == pytest.approx([0.05, 0.01])
    assert not result.complete
    assert result.count == 1
    assert result.inspected == 1


def test_sample_comparisons_share_the_scan_deadline(monkeypatch):
    from tldw_Server_API.app.core.Character_Chat import dictionary_conflicts

    calls = []

    class Sample:
        def search(self, value, *, timeout):
            calls.append((value, timeout))
            return True

    monkeypatch.setattr(regex_safety, "safe_compile_regex", lambda *args: Sample())
    entries = [
        {"id": 1, "type": "regex", "pattern": "^sample$"},
        {"id": 2, "type": "regex", "pattern": "sample"},
    ]
    result = dictionary_conflicts.analyze_pattern_conflicts(entries)
    assert result.complete
    assert result.examples[0]["severity"] == "low"
    assert [value for value, _ in calls] == ["sample", "sample"]
    assert all(0 < timeout <= MAX_REGEX_MATCH_TIME_MS / 1000 for _, timeout in calls)
