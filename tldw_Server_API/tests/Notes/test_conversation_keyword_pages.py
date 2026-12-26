"""Filtered conversation memberships keep request order across SQL page boundaries."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.api.v1.endpoints import notes
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Notes.test_notes_organization_sync_api import _NoopRateLimiter

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    database = CharactersRAGDB(tmp_path / "links.db", client_id="930013", backend=backend)
    try:
        yield database
    finally:
        database.close_all_connections()
        if backend:
            backend.get_pool().close_all()


class _ReadProbe:
    """Measure result rows before any Python slicing."""

    def __init__(self, cursor: Any, sizes: list[int]) -> None:
        self.cursor = cursor
        self.sizes = sizes

    def fetchall(self) -> list[Any]:
        rows = self.cursor.fetchall()
        self.sizes.append(len(rows))
        return rows

    def fetchone(self) -> Any:
        row = self.cursor.fetchone()
        self.sizes.append(int(row is not None))
        return row


async def test_filtered_page_limits_reads_and_keeps_repeated_ids(
    db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"chat-{i}" for i in reversed(range(100))]
    zulu = db.add_keyword("Zulu")
    alpha = db.add_keyword("alpha")
    removed = db.add_keyword("Gone")
    for cid in names:
        db.add_conversation({"id": cid, "root_id": cid, "title": cid, "client_id": "930013"})
        db.link_conversation_to_keyword(cid, zulu)
        db.link_conversation_to_keyword(cid, alpha)
    db.link_conversation_to_keyword(names[0], removed)
    assert db.soft_delete_keyword(removed, expected_version=1)

    sizes = []
    execute = db.execute_query

    def count(query: str, *args: Any, **kwargs: Any) -> Any:
        cursor = execute(query, *args, **kwargs)
        return _ReadProbe(cursor, sizes) if "conversation_keywords" in query else cursor

    monkeypatch.setattr(db, "execute_query", count)
    assert db.keyword_store.list_conversation_keyword_links_for_ids([], 10, 0) == []
    assert db.keyword_store.count_conversation_keyword_links_for_ids([]) == 0
    assert sizes == []
    large = [*names, *(f"missing-{i}" for i in range(550)), *(names * 6)]
    for requested, offset in [(names, 0), ([names[3], "absent", names[1], names[3]], 1), (large, 1201), (names, 201)]:
        expected = [
            {"conversation_id": cid, "keyword_id": kid} for cid in requested if cid in names for kid in (alpha, zulu)
        ]
        sizes.clear()
        result = await notes.list_conversation_keyword_links_endpoint(
            ids=", ".join(requested),
            db=db,
            limit=10,
            offset=offset,
            current_user=SimpleNamespace(id=930013),
            rate_limiter=_NoopRateLimiter(),
            _=None,
        )
        page = expected[offset : offset + 10]
        assert sizes == [len(page), 1]
        assert result["links"] == page
        assert result["total"] == len(expected)
        assert result["has_more"] == (offset + len(page) < len(expected))
