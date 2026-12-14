"""Check the title-only search ranking and row transfer on both ChaCha backends."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import UUID

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    database = CharactersRAGDB(tmp_path / "titles.db", client_id="1", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


def test_deep_page_transfers_only_page_rows(db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """Even a broad query should only send the requested rows to the caller."""
    card = db.add_character_card({"name": "Title test"})
    for index in range(64):
        db.add_conversation({"id": str(UUID(int=index + 1)), "title": "orchard walk", "character_id": card})
    full = db.search_conversations_by_title("orchard", limit=64)
    assert len(full) == 64
    transferred: list[int] = []
    execute = db.execute_query

    def measured(*args: Any, **kwargs: Any) -> Mock:
        cursor = execute(*args, **kwargs)
        proxy = Mock(wraps=cursor)

        def fetchall() -> list[Any]:
            rows = cursor.fetchall()
            transferred.append(len(rows))
            return rows

        proxy.fetchall.side_effect = fetchall
        return proxy

    monkeypatch.setattr(db, "execute_query", measured)
    page = db.search_conversations_by_title("orchard", offset=50, limit=2)
    assert page == full[50:52]
    assert transferred == [2]
    assert {"modified", "hit_id", "top_score"}.isdisjoint(page[0])


def test_scoped_score_and_utc_tie_breaks(db: CharactersRAGDB) -> None:
    """Rank against all in-scope hits before slicing, including microsecond ties."""
    card = db.add_character_card({"name": "Primary"})
    other = db.add_character_card({"name": "Other"})
    ids = [str(UUID(int=n)) for n in range(1, 8)]
    for i in (2, 1, 0, 3, 4, 5, 6):
        db.add_conversation(
            {
                "id": ids[i],
                "character_id": other if i == 4 else card,
                "client_id": "2" if i == 5 else "1",
                "title": "orchard walk" if i < 3 else "orchard " * (3 if i == 3 else 10),
            }
        )
    # ID 0 is earlier despite its lexically later timestamp. IDs 1 and 2 tie.
    for i, stamp in enumerate(
        (
            "2026-01-01T05:00:00.000001+05:00",
            "2026-01-01T00:00:00.000002+00:00",
            "2025-12-31T16:00:00.000002-08:00",
        )
    ):
        db.execute_query("UPDATE conversations SET last_modified = ? WHERE id = ?", (stamp, ids[i]), commit=True)
    db.execute_query("UPDATE conversations SET deleted = ? WHERE id = ?", (True, ids[6]), commit=True)

    full = db.search_conversations_by_title("orchard", character_id=card)
    assert [str(row["id"]) for row in full] == [ids[3], ids[1], ids[2], ids[0]]
    assert full[0]["bm25_norm"] == 1.0
    assert 0 < full[1]["bm25_norm"] < 1.0
    assert full[1]["bm25_norm"] == pytest.approx(full[1]["bm25_raw"] / full[0]["bm25_raw"])
    assert db.search_conversations_by_title("orchard", character_id=card, limit=2, offset=1) == full[1:3]
    assert db.search_conversations_by_title("orchard", character_id=card, offset=4) == []
    assert db.search_conversations_by_title("orchard", limit=0) == []
    assert db.search_conversations_by_title("orchard", offset=-1) == []
    solo = db.add_conversation(
        {
            "title": "orchard walk",
            "assistant_kind": "persona",
            "assistant_id": "orchard-guide",
            "persona_memory_mode": "read_only",
        }
    )
    assert [str(r["id"]) for r in db.search_conversations_by_title("orchard", character_scope="non_character")] == [
        solo
    ]
    assert len(db.search_conversations_by_title("orchard", character_scope="character")) == 5
    assert len(db.search_conversations_by_title("orchard")) == 6
    assert [str(r["id"]) for r in db.search_conversations_by_title("orchard", client_id="2")] == [ids[5]]
