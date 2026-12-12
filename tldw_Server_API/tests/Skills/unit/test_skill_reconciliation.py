"""Cross-request skill reconciliation against a migrated per-owner registry."""

from __future__ import annotations

import asyncio
import threading
from collections import Counter
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.Skills import context_integration, skills_service
from tldw_Server_API.app.core.Skills.exceptions import SkillsError
from tldw_Server_API.app.core.Skills.skills_service import SkillsService

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def db(tmp_path):
    database = CharactersRAGDB(tmp_path / "skills.db", client_id="1")
    try:
        yield database
    finally:
        database.close_all_connections()


def _write(root: Path, name: str, description: str = "Original") -> Path:
    directory = root / "skills" / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\nBody", encoding="utf-8")
    return directory


@pytest.fixture
def parses(monkeypatch):
    calls = Counter()
    original = SkillsService._parse_skill_file

    def tracked(service, directory):
        calls[directory.name] += 1
        return original(service, directory)

    monkeypatch.setattr(SkillsService, "_parse_skill_file", tracked)
    return calls


async def test_fresh_instances_and_concurrent_readers_share_a_completed_scan(tmp_path, db, parses):
    for name in ("alpha", "bravo", "charlie"):
        _write(tmp_path, name)
    readers = [SkillsService(1, tmp_path, db) for _ in range(5)]
    results = await asyncio.gather(*(service.list_skills() for service in readers))
    assert [[row.name for row in page] for page in results] == [["alpha", "bravo", "charlie"]] * 5
    assert "alpha" in await context_integration.get_skills_context_text_async(1, tmp_path, db)
    other = CharactersRAGDB(tmp_path / "skills.db", client_id="1")
    try:
        assert await SkillsService(1, tmp_path, other).get_total_count() == 3
    finally:
        other.close_all_connections()
    assert parses == {"alpha": 1, "bravo": 1, "charlie": 1}


async def test_distinct_registry_owner_and_directory_are_not_debounced(tmp_path, db, parses):
    _write(tmp_path, "alpha")
    await SkillsService(1, tmp_path, db).list_skills()
    await SkillsService(2, tmp_path, db).list_skills()
    _write(tmp_path / "other", "alpha", "Different root")
    result = await SkillsService(2, tmp_path / "other", db).list_skills()
    assert result[0].description == "Different root"
    other = CharactersRAGDB(tmp_path / "second.db", client_id="2")
    try:
        result = await SkillsService(2, tmp_path / "other", other).list_skills()
        assert result[0].description == "Different root"
        assert parses["alpha"] == 4
    finally:
        other.close_all_connections()


async def test_failed_read_never_starts_or_preserves_a_debounce_window(tmp_path, db, monkeypatch):
    _write(tmp_path, "alpha")
    service = SkillsService(1, tmp_path, db)
    await service.list_skills()
    _write(tmp_path, "alpha", "Edited")
    original = db.list_skill_registry

    def failing_page(**kwargs):
        if kwargs.get("include_deleted"):
            raise CharactersRAGDBError("unavailable registry")
        return original(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db, "list_skill_registry", failing_page)
        with pytest.raises(SkillsError, match="unavailable registry"):
            await service._sync_registry_async(force=True)
    assert (await service.list_skills())[0].description == "Edited"


async def test_retry_incomplete_scan_after_transient_insert_error(tmp_path, db, monkeypatch):
    _write(tmp_path, "alpha")
    service = SkillsService(1, tmp_path, db)

    def unavailable(data):
        raise CharactersRAGDBError("temporary write failure")

    with monkeypatch.context() as patch:
        patch.setattr(db, "insert_skill_registry", unavailable)
        assert await service.list_skills() == []
    assert [row.name for row in await service.list_skills()] == ["alpha"]


async def test_later_pages_edit_remove_and_restore_once_across_restart(tmp_path, db, monkeypatch):
    monkeypatch.setattr(skills_service, "SKILL_SYNC_PAGE_SIZE", 2, raising=False)
    original = db.list_skill_registry
    cursors = []

    def bounded_page(**kwargs):
        if kwargs.get("include_deleted"):
            kwargs["limit"] = min(2, kwargs["limit"])
            cursors.append(kwargs.get("after_name"))
        return original(**kwargs)

    monkeypatch.setattr(db, "list_skill_registry", bounded_page)
    for name in ("alfa", "bravo", "charlie", "delta", "echo", "foxtrot"):
        _write(tmp_path, name)
    service = SkillsService(1, tmp_path, db, sync_interval=0)
    await service.list_skills()
    previous = db.get_skill_registry("foxtrot")
    _write(tmp_path, "echo", "Changed")
    away = tmp_path / "away"
    (tmp_path / "skills" / "foxtrot").rename(away)
    await service.list_skills()
    assert db.get_skill_registry("echo")["description"] == "Changed"
    assert db.get_skill_registry("echo")["version"] == 2
    assert db.get_skill_registry("foxtrot", include_deleted=True)["version"] == 2
    assert db.get_skill_registry("foxtrot") is None

    away.rename(tmp_path / "skills" / "foxtrot")
    _write(tmp_path, "foxtrot", "Back again")
    fresh = [SkillsService(1, tmp_path, db) for _ in range(3)]
    await asyncio.gather(*(item._sync_registry_async(force=True) for item in fresh))
    row = db.get_skill_registry("foxtrot")
    assert (row["uuid"], row["description"], row["version"]) == (previous["uuid"], "Back again", 3)
    assert db.get_skill_registry("echo")["version"] == 2
    assert cursors[1:5] == [None, "bravo", "delta", "foxtrot"]


async def test_external_edit_is_visible_after_refresh_and_expiry(tmp_path, db, monkeypatch):
    now = 100.0
    parse = SkillsService._parse_skill_file

    def slow_parse(service, directory):
        nonlocal now
        now += 10  # Each full scan takes longer than the debounce interval.
        return parse(service, directory)

    monkeypatch.setattr(SkillsService, "_parse_skill_file", slow_parse)
    monkeypatch.setattr(skills_service, "time", type("Clock", (), {"monotonic": lambda: now}))
    _write(tmp_path, "alpha")
    service = SkillsService(1, tmp_path, db)
    await service.list_skills()
    _write(tmp_path, "alpha", "First edit")
    assert (await SkillsService(1, tmp_path, db).list_skills())[0].description == "Original"
    await service._sync_registry_async(force=True)
    assert db.get_skill_registry("alpha")["description"] == "First edit"
    _write(tmp_path, "alpha", "Second edit")
    now += 6
    assert (await service.list_skills())[0].description == "Second edit"


async def test_context_setup_and_registry_reads_leave_loop_free(tmp_path, db, monkeypatch):
    _write(tmp_path, "alpha")
    loop = asyncio.get_running_loop()
    caller = threading.get_ident()
    threads = set()
    progressed = threading.Event()
    original = db._ensure_skill_registry_table

    def slow_check():
        threads.add(threading.get_ident())
        if threading.get_ident() != caller:
            loop.call_soon_threadsafe(progressed.set)
            if not progressed.wait(timeout=2):
                raise RuntimeError("event loop stalled")
        return original()

    service = SkillsService(1, tmp_path, db)
    monkeypatch.setattr(db, "_ensure_skill_registry_table", slow_check)
    assert [row.name for row in await service.list_skills()] == ["alpha"]
    assert await service.get_total_count() == 1
    assert "alpha" in await context_integration.get_skills_context_text_async(1, tmp_path, db)
    tools = await context_integration.add_skill_tool_to_tools_list_async([], 1, tmp_path, db)
    assert tools[0]["function"]["name"] == "Skill"
    assert progressed.is_set() and caller not in threads


async def test_cancelled_reader_cannot_cancel_a_shared_scan(tmp_path, db, monkeypatch):
    _write(tmp_path, "alpha")
    start = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    calls = []
    original = SkillsService._parse_skill_file

    def parse(service, directory):
        calls.append(directory.name)
        loop.call_soon_threadsafe(start.set)
        if not release.wait(timeout=5):
            raise RuntimeError("reader never released the scan")
        return original(service, directory)

    monkeypatch.setattr(SkillsService, "_parse_skill_file", parse)
    first, second = (SkillsService(1, tmp_path, db, sync_interval=0) for _ in range(2))
    owner = asyncio.create_task(first.list_skills())
    await asyncio.wait_for(start.wait(), timeout=5)
    waiter = asyncio.create_task(second.list_skills())
    await asyncio.sleep(0)
    waiter.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert [row.name for row in await owner] == ["alpha"]
    assert calls == ["alpha"]
