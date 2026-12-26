"""The local organization-only PATCH helper settles links and version together (#3157)."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoint
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    BackendManagedTransaction,
    BackendType,
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
    TransactionContextManager,
)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "notes.db", client_id="930010", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def test_local_collection_publication(request, tmp_path, engine, monkeypatch):
    """Check local endpoint settlement, including failures after a physical link change."""
    backend = request.getfixturevalue("pg_restricted_backend") if engine == "postgres" else None
    database = CharactersRAGDB(tmp_path / "collections.db", client_id="1", backend=backend)
    request.addfinalizer(database.close_all_connections)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Sync.v2.server_origin.get_active_server_origin_sync_service_for_user",
        lambda _: None,
    )
    deps = {
        "db": database,
        "current_user": SimpleNamespace(id=1),
        "rate_limiter": SimpleNamespace(check_user_rate_limit=AsyncMock(return_value=(True, {}))),
    }
    database.merge_keywords(
        source_keyword_id=database.add_keyword("Alias"),
        target_keyword_id=database.add_keyword("Canonical"),
        expected_source_version=1,
    )
    parent = database.add_keyword_collection("Parent")

    async def create():
        return await notes_endpoint.create_keyword_collection_endpoint(
            notes_endpoint.KeywordCollectionCreate(name="Original", keywords=["First"]), **deps,
        )

    @contextmanager
    def fail_after(method):
        original = getattr(database, method)

        def fail(*args, **kwargs):
            assert original(*args, **kwargs)
            raise CharactersRAGDBError("Injected after membership write")

        with monkeypatch.context() as patch:
            patch.setattr(database, method, fail)
            with pytest.raises(HTTPException) as error:
                yield
            assert error.value.status_code == 500

    with fail_after("link_collection_to_keyword"):
        await create()
    with chacha_operation(independent=True):
        assert database.get_keyword_collection_by_name("Original") is None
        assert database.get_keyword_by_text("First") is None

    created = await create()
    cid = created["id"]

    async def update(version, **changes):
        return await notes_endpoint.update_keyword_collection_endpoint(
            cid, notes_endpoint.KeywordCollectionUpdate(**changes), expected_version=version, **deps,
        )

    def check(name, version, keywords, parent_id=None):
        with chacha_operation(independent=True):
            row = database.get_keyword_collection_by_id(cid)
            assert (row["name"], row["version"], row["parent_id"]) == (name, version, parent_id)
            assert sorted(k["keyword"] for k in database.get_keywords_for_collection(cid)) == keywords

    check("Original", 1, ["First"])
    changes = {"name": "Changed", "parent_id": parent, "keywords": ["Alias", "Canonical", "New"]}
    for method in ("unlink_collection_from_keyword", "link_collection_to_keyword"):
        with fail_after(method):
            await update(1, **changes)
        check("Original", 1, ["First"])
        with chacha_operation(independent=True):
            assert database.get_keyword_by_text("New") is None

    updated = await update(1, **changes)
    assert sorted(k["keyword"] for k in updated["keywords"]) == ["Canonical", "New"]
    check("Changed", 2, ["Canonical", "New"], parent)
    with pytest.raises(HTTPException) as stale:
        await update(1, keywords=["Stale"])
    assert stale.value.status_code == 409
    assert (await update(2, keywords=["Alias", "New"]))["version"] == 2
    check("Changed", 2, ["Canonical", "New"], parent)

    with _discard_committed_checkout(database, monkeypatch):
        cleared = await update(2, keywords=[])
    assert cleared["keywords"] == []
    check("Changed", 3, [], parent)
    await update(3, keywords=["Alias"])
    check("Changed", 4, ["Canonical"], parent)
    await update(4, name="Renamed")
    check("Renamed", 5, ["Canonical"], parent)


def _tag(db: CharactersRAGDB, note_id: str, keyword: str) -> None:
    existing = db.get_keyword_by_text(keyword)
    keyword_id = existing["id"] if existing else db.add_keyword(keyword)
    db.link_note_to_keyword(note_id, keyword_id)


def _tags(db: CharactersRAGDB, note_id: str) -> list[str]:
    return sorted(row["keyword"] for row in db.get_keywords_for_note(note_id))


def _folders(db: CharactersRAGDB, note_id: str) -> list[str]:
    return sorted(row["path"] for row in db.get_note_folders_for_note(note_id))


def _version(db: CharactersRAGDB, note_id: str) -> int:
    note = db.get_note_by_id(note_id)
    assert note is not None
    return int(note["version"])


def test_stale_bump_note_version_raises_and_keeps_the_version(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")

    assert db.note_store.bump_note_version(note_id, 1) == 2
    with pytest.raises(ConflictError):
        db.note_store.bump_note_version(note_id, 1)

    assert _version(db, note_id) == 2


def test_stale_tags_only_relink_rolls_back_its_keyword_links(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    _tag(db, note_id, "Alpha")

    first = notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Beta"], folder_paths=None, bump_from_version=1
    )
    assert first is not None and first["failed_count"] == 0
    assert (_tags(db, note_id), _version(db, note_id)) == (["Beta"], 2)

    # A second client that also read version 1 relinks after the first one won.
    with pytest.raises(ConflictError):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=["Gamma"], folder_paths=None, bump_from_version=1
        )

    assert (_tags(db, note_id), _version(db, note_id)) == (["Beta"], 2)
    assert db.get_keyword_by_text("Gamma") is None


def test_stale_no_op_is_rejected_after_a_concurrent_note_edit(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    _tag(db, note_id, "Alpha")
    assert db.note_store.bump_note_version(note_id, 1) == 2

    with pytest.raises(ConflictError):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=["alpha"], folder_paths=None, bump_from_version=1,
        )
    assert (_tags(db, note_id), _version(db, note_id)) == (["Alpha"], 2)


def test_relink_reuses_committed_keyword_and_deduplicates_merge_alias(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    source = db.add_keyword("Old Gamma")
    survivor = db.add_keyword("Gamma")
    db.merge_keywords(source_keyword_id=source, target_keyword_id=survivor, expected_source_version=1)
    summary = notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Old Gamma", "gamma"], folder_paths=None, bump_from_version=1,
    )

    assert summary is not None and summary["failed_count"] == 0
    assert [row["id"] for row in db.get_keywords_for_note(note_id)] == [survivor]
    notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Old Gamma"], folder_paths=None, bump_from_version=2,
    )
    assert (_tags(db, note_id), _version(db, note_id)) == (["Gamma"], 2)


def test_relink_restores_a_keyword_with_a_retained_note_link(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    keyword_id = db.add_keyword("Alpha")
    assert db.link_note_to_keyword(note_id, keyword_id)
    assert db.soft_delete_keyword(keyword_id, expected_version=1)
    assert _tags(db, note_id) == []

    notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=["Alpha"], folder_paths=None, bump_from_version=1,
    )

    assert [row["id"] for row in db.get_keywords_for_note(note_id)] == [keyword_id]
    assert _version(db, note_id) == 2


def test_folders_only_relink_checks_version_and_keeps_no_op_version(db: CharactersRAGDB) -> None:
    note_id = db.add_note(title="Filed", content="Body")
    notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=None, folder_paths=["Work/Shared"], bump_from_version=1,
    )
    assert (_folders(db, note_id), _version(db, note_id)) == (["Work", "Work/Shared"], 2)

    notes_endpoint._sync_note_organization(
        db, note_id=note_id, keywords=None, folder_paths=["Work/Shared"], bump_from_version=2,
    )
    with pytest.raises(ConflictError):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=None, folder_paths=["Stale"], bump_from_version=1,
        )
    assert (_folders(db, note_id), _version(db, note_id)) == (["Work", "Work/Shared"], 2)
    assert {row["path"] for row in db.list_note_folders()} == {"Work", "Work/Shared"}


def test_relink_settles_keyword_creation_folders_and_bump_together(db: CharactersRAGDB, monkeypatch) -> None:
    note_id = db.add_note(title="Tagged", content="Body")
    _tag(db, note_id, "Alpha")
    db.sync_note_folders(note_id, ["Starting"])
    bump = db.note_store.bump_note_version
    error_type = BackendDatabaseError if db.backend_type == BackendType.POSTGRESQL else sqlite3.OperationalError

    def fail_after_bump(*args, **kwargs):
        assert bump(*args, **kwargs) == 2
        assert _tags(db, note_id) == ["Delta"]
        assert _folders(db, note_id) == ["Next", "Next/Child"]
        raise error_type("Internal driver detail after version write")

    monkeypatch.setattr(db.note_store, "bump_note_version", fail_after_bump)
    with pytest.raises(CharactersRAGDBError, match="Failed to update note organization"):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=["Delta"], folder_paths=["Next/Child"], bump_from_version=1,
        )
    assert (_tags(db, note_id), _folders(db, note_id), _version(db, note_id)) == (["Alpha"], ["Starting"], 1)
    assert db.get_keyword_by_text("Delta") is None
    assert [row["path"] for row in db.list_note_folders()] == ["Starting"]


@contextmanager
def _discard_committed_checkout(db: CharactersRAGDB, monkeypatch):
    manager_type = BackendManagedTransaction if db.backend_type == BackendType.POSTGRESQL else TransactionContextManager
    finish = manager_type._finish_publication
    discarded = []

    def discard_after_commit(manager, *, discard=False):
        admission = manager._publication_admission
        if admission.native_outcome == "committed":
            discarded.append(admission.connection)
            discard = True
        return finish(manager, discard=discard)

    with monkeypatch.context() as patch:
        patch.setattr(manager_type, "_finish_publication", discard_after_commit)
        yield
    assert len(discarded) == 1


def test_relink_does_not_report_a_confirmed_commit_as_failed(db: CharactersRAGDB, monkeypatch) -> None:
    note_id = db.add_note(title="Filed", content="Body")
    with _discard_committed_checkout(db, monkeypatch):
        notes_endpoint._sync_note_organization(
            db, note_id=note_id, keywords=None, folder_paths=["Filed"], bump_from_version=1,
        )

    assert (_folders(db, note_id), _version(db, note_id)) == (["Filed"], 2)



def test_linking_or_unlinking_one_keyword_advances_the_version_when_the_links_change(
    db: CharactersRAGDB,
) -> None:
    """The single-tag routes are edits too (W5-6), and a no-op leaves the version alone."""
    note_id = db.add_note(title="Tagged", content="Body")
    keyword_id = db.add_keyword("Alpha")

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)
    assert (_tags(db, note_id), _version(db, note_id)) == (["Alpha"], 2)
    assert not notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)
    assert _version(db, note_id) == 2

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=False)
    assert (_tags(db, note_id), _version(db, note_id)) == ([], 3)
    assert not notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=False)
    assert _version(db, note_id) == 3



def test_a_single_tag_relink_racing_an_edit_still_links_and_advances(db: CharactersRAGDB, monkeypatch) -> None:
    """The single-tag routes take no expected-version, so an edit that commits just
    before their version write must not fail them: the version moves on from there."""
    note_id = db.add_note(title="Tagged", content="Body")
    keyword_id = db.add_keyword("Alpha")
    edited = False

    def edit_first(write):
        def wrapper(*args, **kwargs):
            nonlocal edited
            if not edited:
                edited = True
                db.update_note(note_id, {"content": "Edited elsewhere"}, expected_version=1)
            return write(*args, **kwargs)

        return wrapper

    # Whichever write the route uses to move the version, another edit lands just before it.
    for name in ("bump_note_version", "advance_note_version"):
        if hasattr(db.note_store, name):
            monkeypatch.setattr(db.note_store, name, edit_first(getattr(db.note_store, name)))

    assert notes_endpoint._relink_one_note_keyword(db, note_id=note_id, keyword_id=keyword_id, link=True)

    assert edited
    assert (_tags(db, note_id), _version(db, note_id)) == (["Alpha"], 3)
    assert db.get_note_by_id(note_id)["content"] == "Edited elsewhere"
