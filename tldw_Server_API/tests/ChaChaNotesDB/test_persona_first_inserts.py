"""Concurrent persona first writes on SQLite and PostgreSQL."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import UniqueConstraintError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendConnectionWrapper,
    BackendType,
    CharactersRAGDB,
    ConflictError,
)
from tldw_Server_API.app.core.Persona.buddy import derive_persona_buddy_core

pytestmark = pytest.mark.integration

OWNER = "1369"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Use the shared PostgreSQL fixture or a file-backed SQLite database."""
    config = request.getfixturevalue("pg_database_config") if request.param == "postgres" else None
    backend = DatabaseBackendFactory.create_backend(config) if config else None
    database = CharactersRAGDB(tmp_path / "persona.db", client_id=OWNER, backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


def _race(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
    write: Callable[[int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Synchronize PostgreSQL at INSERT and SQLite just before its exclusive writer lock."""
    both_ready = Event()
    barrier = Barrier(2, action=both_ready.set, timeout=15)
    original = BackendConnectionWrapper.execute

    def synchronized(connection: BackendConnectionWrapper, query: str, *args: Any, **kwargs: Any) -> Any:
        if query.lstrip().startswith(f"INSERT INTO {table}"):
            barrier.wait()
        return original(connection, query, *args, **kwargs)

    def writer(index: int) -> dict[str, Any]:
        with chacha_operation(independent=True):
            if db.backend_type == BackendType.SQLITE:
                db.get_connection()
                barrier.wait()
            with db.transaction():
                return write(index)

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as pool:
        if db.backend_type == BackendType.POSTGRESQL:
            patch.setattr(BackendConnectionWrapper, "execute", synchronized)
        results = list(pool.map(writer, (1, 2)))
    assert both_ready.is_set()
    return results


def _buddy(persona_id: str) -> dict[str, Any]:
    return {
        "persona_id": persona_id,
        "user_id": OWNER,
        "source_fingerprint": "shared",
        "derivation_version": 1,
        "derived_core": derive_persona_buddy_core({"id": persona_id}),
    }


@pytest.mark.parametrize("distinct", [False, True], ids=["identical", "merge"])
def test_concurrent_buddy_first_writes(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, distinct: bool) -> None:
    persona_id = db.create_persona_profile({"user_id": OWNER, "name": "Buddy"})
    values = _buddy(persona_id)

    def write(index: int) -> dict[str, Any]:
        overlay = {f"key{index}": True} if distinct else {"ambient_mode": "off"}
        result = db.upsert_persona_buddy(**values, overlay_preferences=overlay)
        # A second statement on the caller's transaction must see the canonical row.
        assert result == db.get_persona_buddy(persona_id=persona_id, user_id=OWNER)
        return result

    results = _race(db, monkeypatch, "persona_buddies", write)
    stored = db.get_persona_buddy(persona_id=persona_id, user_id=OWNER)
    assert stored == max(results, key=lambda item: item["version"])
    if distinct:
        assert stored["overlay_preferences"] == {"key1": True, "key2": True}
        assert stored["version"] == 2
    else:
        assert results[0] == results[1]
        assert stored["version"] == 1
    assert db.upsert_persona_buddy(**values, overlay_preferences=stored["overlay_preferences"]) == stored


def _source(db: CharactersRAGDB) -> dict[str, str]:
    persona_id = db.create_persona_profile({"user_id": OWNER, "name": "Library"})
    pack = db.create_persona_visual_pack(
        persona_id=persona_id,
        user_id=OWNER,
        title="Initial pack",
        manifest={"manifest_version": 1, "renderer_type": "sprite_frames", "states": {}, "animations": {}},
    )
    return {"user_id": OWNER, "source_persona_id": persona_id, "source_pack_id": pack["id"]}


def test_concurrent_library_first_writes(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source(db)

    def write(index: int) -> dict[str, Any]:
        result = db.upsert_persona_visual_library_item(**source, item_id=f"item-{index}", title=f"Title {index}")
        assert result == db.get_persona_visual_library_item_by_source(**source)
        assert result["title"] == f"Title {index}"
        return result

    results = _race(db, monkeypatch, "persona_visual_library_items", write)
    first, second = sorted(results, key=lambda item: item["version"])
    assert [first["version"], second["version"]] == [1, 2]
    assert first["id"] == second["id"]
    assert db.list_persona_visual_library_items(user_id=OWNER) == [second]


def test_library_identity_ownership_and_recreation(db: CharactersRAGDB) -> None:
    source = _source(db)
    first = db.upsert_persona_visual_library_item(**source)
    with pytest.raises(ConflictError):
        db.upsert_persona_visual_library_item(**{**source, "user_id": "other"})
    updated = db.upsert_persona_visual_library_item(**source, notes="Review", tags=[" Calm "])
    assert updated["id"] == first["id"]
    assert (updated["version"], updated["notes"], updated["tags"]) == (2, "Review", ["calm"])
    assert db.soft_delete_persona_visual_library_item(item_id=first["id"], user_id=OWNER)
    with pytest.raises((sqlite3.IntegrityError, UniqueConstraintError)):
        db.upsert_persona_visual_library_item(**source, item_id=first["id"])
    recreated = db.upsert_persona_visual_library_item(**source)
    assert recreated["id"] != first["id"]
    assert recreated["version"] == 1
    assert db.list_persona_visual_library_items(user_id=OWNER) == [recreated]
    assert len(db.list_persona_visual_library_items(user_id=OWNER, include_deleted=True)) == 2


def test_buddy_does_not_swallow_unrelated_uniqueness_failures(db: CharactersRAGDB) -> None:
    first, other = [db.create_persona_profile({"user_id": OWNER, "name": name}) for name in ("A", "B")]
    db.execute_query("CREATE UNIQUE INDEX test_buddy_key ON persona_buddies(source_fingerprint)", commit=True)
    original = db.upsert_persona_buddy(**_buddy(first), overlay_preferences={})
    with pytest.raises((sqlite3.IntegrityError, UniqueConstraintError)):
        db.upsert_persona_buddy(**_buddy(other), overlay_preferences={})
    assert db.get_persona_buddy(persona_id=first, user_id=OWNER) == original
    assert db.get_persona_buddy(persona_id=other, user_id=OWNER) is None
