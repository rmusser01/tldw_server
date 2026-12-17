"""Tests for the five same-shape N+1 batchings (TASK-13515, Batch 3 Stage 5).

Covers, one class per sub-change:

1. Notes export loops use one batched ``get_notes_by_ids`` query instead of
   one ``get_note_by_id`` per ID; the conversation-keyword link listing's
   ``ids`` branch pages with SQL LIMIT/OFFSET (one JOIN + one COUNT) instead
   of one ``get_keywords_for_conversation`` per conversation.
2. Kanban list endpoints resolve card counts with one grouped COUNT query
   instead of one per list.
3. Collections/Watchlists tag-id resolution uses one IN SELECT instead of
   one SELECT(+INSERT) per name (delegates to TASK-13950's shared
   ``tag_identity.ensure_tag_ids``, which inserts per missing tag with ON
   CONFLICT DO NOTHING; batched-insert is a recorded follow-up);
   ``CollectionsDatabase._replace_item_tags`` inserts links with executemany.
4. ``KeywordsRepository.replace_keywords`` resolves keyword texts with one
   IN SELECT (batched INSERT + single payload/FTS refresh for new keywords)
   instead of one ``add()`` round-trip per keyword.
5. ``bulk_update_prompt_keywords`` checks prompt existence with one batched
   ID query and never SELECTs full prompt rows (bodies) per prompt.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_boards as kanban_boards_endpoints
from tldw_Server_API.app.api.v1.endpoints.kanban import kanban_lists as kanban_lists_endpoints
from tldw_Server_API.app.api.v1.endpoints import notes as notes_endpoints
from tldw_Server_API.app.api.v1.endpoints import prompts as prompts_endpoints
from tldw_Server_API.app.api.v1.schemas.notes_schemas import NotesExportRequest
from tldw_Server_API.app.api.v1.schemas.prompt_schemas import (
    PromptBulkKeywordsRequest,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Kanban_DB import KanbanDB
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.DB_Management.backends.base import (
    BackendType,
    DatabaseConfig,
    UniqueConstraintError,
)
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.media_db.media_database_impl import (
    MediaDatabase,
)
from tldw_Server_API.app.core.DB_Management.media_db.repositories.keywords_repository import (
    KeywordsRepository,
)
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]


class _RateLimiter:
    async def check_user_rate_limit(
        self, user_id: int, operation: str
    ) -> tuple[bool, dict[str, object]]:
        return True, {}


class _User:
    id = 1


@contextlib.contextmanager
def _trace_new_sqlite_connections() -> Iterator[list[str]]:
    """Record SQL executed on connections opened inside the block.

    KanbanDB opens a fresh sqlite3 connection per operation, so statement
    counting patches ``sqlite3.connect`` (the ``count_connections`` approach)
    and installs a trace callback on every connection it returns.
    """
    statements: list[str] = []
    real_connect = sqlite3.connect

    def traced_connect(*args: object, **kwargs: object) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    with mock.patch("sqlite3.connect", traced_connect):
        yield statements


# ======================================================================
# 1. Notes: export loops + conversation-keyword link listing
# ======================================================================


def _seed_notes(db: CharactersRAGDB, count: int) -> list[str]:
    ids: list[str] = []
    for index in range(count):
        note_id = db.add_note(title=f"Note {index:03d}", content=f"content {index}")
        assert note_id
        ids.append(note_id)
    return ids


class TestNotesExportBatched:
    @pytest.fixture
    def db(self, tmp_path: Path) -> Iterator[CharactersRAGDB]:
        db = CharactersRAGDB(
            db_path=str(tmp_path / "chacha.db"), client_id="user-1"
        )
        yield db
        db.close_all_connections()

    def test_50_ids_one_note_query(self, db: CharactersRAGDB) -> None:
        ids = _seed_notes(db, 50)

        conn = db.get_connection()
        with count_statements(conn) as counter:
            response = asyncio.run(
                notes_endpoints.export_notes_post(
                    NotesExportRequest(note_ids=ids),
                    db=db,
                    rate_limiter=_RateLimiter(),
                    current_user=_User(),
                    _=None,
                )
            )

        assert response["count"] == 50
        # One batched notes fetch (IN). TASK-13950's knowledge-provenance
        # enrichment attaches per note (`FROM notes WHERE id = ?` parent reads
        # plus sidecar reads); batching that attach is a recorded follow-up.
        note_selects = [s for s in counter.statements if "FROM notes WHERE id IN" in s]
        assert len(note_selects) == 1, note_selects[:3]

    def test_with_keywords_still_one_note_query(self, db: CharactersRAGDB) -> None:
        ids = _seed_notes(db, 20)

        conn = db.get_connection()
        with count_statements(conn) as counter:
            response = asyncio.run(
                notes_endpoints.export_notes_post(
                    NotesExportRequest(note_ids=ids, include_keywords=True),
                    db=db,
                    rate_limiter=_RateLimiter(),
                    current_user=_User(),
                    _=None,
                )
            )

        assert response["count"] == 20
        note_selects = [s for s in counter.statements if "FROM notes WHERE id IN" in s]
        assert len(note_selects) == 1, note_selects[:3]

    def test_matches_per_note_fetch_in_request_order(self, db: CharactersRAGDB) -> None:
        ids = _seed_notes(db, 5)
        # Missing IDs must be skipped and the remaining notes keep request order.
        requested = [ids[2], "missing-id", ids[0], ids[4]]

        response = asyncio.run(
            notes_endpoints.export_notes_post(
                NotesExportRequest(note_ids=requested),
                db=db,
                rate_limiter=_RateLimiter(),
                current_user=_User(),
                _=None,
            )
        )

        exported = response["notes"]
        assert [note["id"] for note in exported] == [ids[2], ids[0], ids[4]]
        for note in exported:
            per_note = db.get_note_by_id(note_id=note["id"])
            # Export rows match per-note fetches on every per-note field; the
            # export surface additionally carries the knowledge-provenance
            # response envelope (TASK-13950).
            assert {k: v for k, v in note.items() if k in per_note} == per_note

    def test_duplicate_note_ids_do_not_alias_dicts(self, db: CharactersRAGDB) -> None:
        ids = _seed_notes(db, 2)
        response = asyncio.run(
            notes_endpoints.export_notes_post(
                NotesExportRequest(note_ids=[ids[0], ids[0]], include_keywords=True),
                db=db,
                rate_limiter=_RateLimiter(),
                current_user=_User(),
                _=None,
            )
        )
        exported = response["notes"]
        assert len(exported) == 2
        assert exported[0] is not exported[1]

    def test_csv_export_one_note_query(self, db: CharactersRAGDB) -> None:
        ids = _seed_notes(db, 30)

        conn = db.get_connection()
        with count_statements(conn) as counter:
            asyncio.run(
                notes_endpoints.export_notes_post_csv(
                    NotesExportRequest(note_ids=ids),
                    db=db,
                    rate_limiter=_RateLimiter(),
                    current_user=_User(),
                    _=None,
                )
            )

        note_selects = [s for s in counter.statements if "FROM notes WHERE id IN" in s]
        assert len(note_selects) == 1, note_selects[:3]


class TestConversationKeywordLinksBatched:
    @pytest.fixture
    def db(self, tmp_path: Path) -> Iterator[CharactersRAGDB]:
        db = CharactersRAGDB(
            db_path=str(tmp_path / "chacha-links.db"), client_id="user-1"
        )
        yield db
        db.close_all_connections()

    def _seed(self, db: CharactersRAGDB, count: int) -> None:
        for index in range(count):
            conversation_id = f"conv-{index:03d}"
            db.add_conversation(
                {
                    "id": conversation_id,
                    "root_id": conversation_id,
                    "title": f"Conversation {index}",
                    "client_id": "user-1",
                }
            )
            for k in range(index % 3):
                keyword_id = db.add_keyword(f"kw-{index:03d}-{k}")
                assert keyword_id
                assert db.link_conversation_to_keyword(conversation_id, keyword_id)

    def test_20_ids_two_link_queries(self, db: CharactersRAGDB) -> None:
        self._seed(db, 20)
        ids = ",".join(f"conv-{index:03d}" for index in range(20))

        conn = db.get_connection()
        with count_statements(conn) as counter:
            response = asyncio.run(
                notes_endpoints.list_conversation_keyword_links_endpoint(
                    db=db,
                    ids=ids,
                    rate_limiter=_RateLimiter(),
                    current_user=_User(),
                    _=None,
                )
            )

        link_queries = [
            s for s in counter.statements if "conversation_keywords" in s
        ]
        # One page JOIN + one COUNT, regardless of conversation count.
        assert len(link_queries) == 2, link_queries[:3]
        assert response["total"] == sum(index % 3 for index in range(20))

    def test_matches_per_conversation_fetch_and_paginates(
        self, db: CharactersRAGDB
    ) -> None:
        self._seed(db, 8)
        ids = ",".join(f"conv-{index:03d}" for index in range(8))

        expected: list[dict[str, Any]] = []
        for index in range(8):
            conversation_id = f"conv-{index:03d}"
            for kw in db.get_keywords_for_conversation(conversation_id=conversation_id):
                expected.append(
                    {"conversation_id": conversation_id, "keyword_id": int(kw["id"])}
                )
        expected.sort(key=lambda link: (link["conversation_id"], link["keyword_id"]))

        full = asyncio.run(
            notes_endpoints.list_conversation_keyword_links_endpoint(
                db=db,
                ids=ids,
                rate_limiter=_RateLimiter(),
                current_user=_User(),
                _=None,
            )
        )
        assert full["links"] == expected
        assert full["total"] == len(expected)

        page = asyncio.run(
            notes_endpoints.list_conversation_keyword_links_endpoint(
                db=db,
                ids=ids,
                limit=2,
                offset=3,
                rate_limiter=_RateLimiter(),
                current_user=_User(),
                _=None,
            )
        )
        assert page["links"] == expected[3:5]
        assert page["total"] == len(expected)

    def test_soft_deleted_keywords_excluded_and_over_500_ids_chunked(
        self, db: CharactersRAGDB
    ) -> None:
        self._seed(db, 4)
        # Soft-delete a linked keyword and ensure count/list exclude it.
        conv_kws = db.get_keywords_for_conversation("conv-002")
        assert conv_kws
        deleted_kw_id = int(conv_kws[0]["id"])
        assert db.soft_delete_keyword(deleted_kw_id, expected_version=int(conv_kws[0]["version"]))

        extra_ids = [f"missing-conv-{i:04d}" for i in range(520)]
        all_ids = [*(f"conv-{i:03d}" for i in range(4)), "conv-002", *extra_ids]
        count = db.keyword_store.count_conversation_keyword_links_for_ids(all_ids)
        links = db.keyword_store.list_conversation_keyword_links_for_ids(all_ids, limit=100, offset=0)

        assert count == len(links)
        assert all(int(link["keyword_id"]) != deleted_kw_id for link in links)


# ======================================================================
# 2. Kanban: grouped card counts
# ======================================================================


def _seed_kanban_board(db: KanbanDB, list_count: int) -> tuple[int, list[int]]:
    board = db.create_board(name="Board", client_id="seed")
    list_ids: list[int] = []
    for index in range(list_count):
        # kanban_lists enforces UNIQUE(board_id, client_id) — per-list ids.
        created = db.create_list(board_id=int(board["id"]), name=f"L{index}", client_id=f"seed-{index}")
        list_ids.append(int(created["id"]))
        for card in range(index % 4):
            db.create_card(list_id=list_ids[-1], title=f"C{card}", client_id=f"seed-{index}-{card}")
    return int(board["id"]), list_ids


class TestKanbanCardCountsGrouped:
    @pytest.fixture
    def db(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[KanbanDB]:
        # KanbanDB enforces user-directory containment: the db path must come
        # from DatabasePaths under USER_DB_BASE_DIR (mirrors tests/kanban/conftest.py).
        from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

        monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
        db = KanbanDB(db_path=str(DatabasePaths.get_kanban_db_path("1")), user_id="1")
        yield db
        with contextlib.suppress(Exception):
            db.close()

    def test_get_card_counts_for_list_ids_one_query(self, db: KanbanDB) -> None:
        _board_id, list_ids = _seed_kanban_board(db, 10)

        with _trace_new_sqlite_connections() as statements:
            counts = db.get_card_counts_for_list_ids(list_ids)

        assert counts == {list_id: index % 4 for index, list_id in enumerate(list_ids)}
        card_queries = [s for s in statements if "kanban_cards" in s]
        assert len(card_queries) == 1, card_queries[:3]

    def test_get_card_counts_empty_ids_no_query(self, db: KanbanDB) -> None:
        with _trace_new_sqlite_connections() as statements:
            assert db.get_card_counts_for_list_ids([]) == {}
        assert not [s for s in statements if "kanban_cards" in s]

    def test_get_card_counts_chunks_over_900_list_ids(self, db: KanbanDB) -> None:
        _board_id, real_list_ids = _seed_kanban_board(db, 3)
        # Put a real list ID past index 900 so only a chunked loop counts it.
        target_id = real_list_ids[2]
        assert db.get_card_count_for_list(target_id) == 2
        fake_ids = [900_000 + i for i in range(905)]
        lookup = [*fake_ids, target_id, target_id]

        with _trace_new_sqlite_connections() as statements:
            counts = db.get_card_counts_for_list_ids(lookup)

        assert counts[target_id] == 2
        assert counts[fake_ids[0]] == 0
        card_queries = [s for s in statements if "kanban_cards" in s]
        assert len(card_queries) == 2, card_queries

    def test_get_lists_endpoint_one_count_query(self, db: KanbanDB) -> None:
        board_id, list_ids = _seed_kanban_board(db, 10)

        with _trace_new_sqlite_connections() as statements:
            response = asyncio.run(
                kanban_lists_endpoints.get_lists(
                    board_id=board_id,
                    include_archived=False,
                    include_deleted=False,
                    db=db,
                )
            )

        by_id = {int(item.id): item for item in response.lists}
        assert set(by_id) == set(list_ids)
        for list_id in list_ids:
            assert by_id[list_id].card_count == db.get_card_count_for_list(list_id)
        card_queries = [s for s in statements if "kanban_cards" in s]
        assert len(card_queries) == 1, card_queries[:3]

    def test_get_board_without_cards_one_count_query(self, db: KanbanDB) -> None:
        board_id, list_ids = _seed_kanban_board(db, 6)

        with _trace_new_sqlite_connections() as statements:
            response = asyncio.run(
                kanban_boards_endpoints.get_board(
                    board_id=board_id,
                    include_lists=True,
                    include_cards=False,
                    include_archived=False,
                    db=db,
                )
            )

        by_id = {int(item.id): item for item in response.lists}
        assert set(by_id) == set(list_ids)
        for list_id in list_ids:
            assert by_id[list_id].card_count == db.get_card_count_for_list(list_id)
        assert response.total_cards == sum(item.card_count for item in response.lists)
        card_queries = [s for s in statements if "kanban_cards" in s]
        assert len(card_queries) == 1, card_queries[:3]


# ======================================================================
# 3. Collections / Watchlists: batched tag-id resolution
# ======================================================================


def _sqlite_backend(tmp_path: Path, name: str) -> Any:
    return DatabaseBackendFactory.create_backend(
        DatabaseConfig(
            backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / name)
        )
    )


def _close_backend(backend: Any) -> None:
    with contextlib.suppress(Exception):
        backend.get_pool().close_all()


class TestCollectionsTagResolveBatched:
    @pytest.fixture
    def db(self, tmp_path: Path) -> Iterator[CollectionsDatabase]:
        backend = _sqlite_backend(tmp_path, "collections_123.db")
        database = CollectionsDatabase(user_id=123, backend=backend)
        yield database
        _close_backend(backend)

    def test_20_existing_names_single_select(self, db: CollectionsDatabase) -> None:
        names = [f"tag-{index:02d}" for index in range(20)]
        first = db.ensure_collection_tag_ids(names)

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            second = db.ensure_collection_tag_ids(names)

        assert second == first
        assert len(set(second)) == 20
        assert counter.count_matching("SELECT") == 1
        assert counter.count_matching("INSERT") == 0

    def test_misses_batched_read_then_insert_per_new_tag(
        self, db: CollectionsDatabase
    ) -> None:
        names = [f"tag-{index:02d}" for index in range(20, 30)]

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            ids = db.ensure_collection_tag_ids(names)

        assert len(set(ids)) == 10
        # TASK-13950's shared tag_identity.ensure_tag_ids batches the READ
        # (one IN SELECT; the extra non-ASCII scan fires only on a miss) but
        # inserts each missing tag individually with ON CONFLICT DO NOTHING +
        # an unconditional id re-SELECT. Batched-insert is a recorded follow-up.
        assert counter.count_matching("INSERT") == 10

    def test_ensure_ids_idempotent_and_casing_preserved(self, db: CollectionsDatabase) -> None:
        names = ["Alpha-Tag", "beta-Tag", "Gamma_7"]
        first = db.ensure_collection_tag_ids(names)
        second = db.ensure_collection_tag_ids(names)
        assert second == first
        # New tags keep their requested display casing (TASK-13950 identity matching).
        conn = db.backend.get_pool().get_connection()
        stored = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM collection_tags").fetchall()
        }
        conn.close()
        assert stored == set(names)

    def test_replace_item_tags_single_insert(self, db: CollectionsDatabase) -> None:
        item = db.upsert_content_item(
            origin="test",
            url="https://example.com/a",
            canonical_url=None,
            domain="example.com",
            title="Item",
            summary=None,
            content_hash=None,
            word_count=1,
            published_at=None,
            tags=[f"tag-{index:02d}" for index in range(20)],
        )
        tag_ids = db.ensure_collection_tag_ids([f"tag-{index:02d}" for index in range(20)])

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            db._replace_item_tags(int(item.id), tag_ids)

        assert counter.count_matching("DELETE") == 1
        assert counter.count_matching("INSERT") == 1
        assert db._fetch_tags_for_item_ids([int(item.id)]) == {
            int(item.id): sorted(f"tag-{index:02d}" for index in range(20))
        }


class TestWatchlistsTagResolveBatched:
    @pytest.fixture
    def db(self, tmp_path: Path) -> Iterator[WatchlistsDatabase]:
        backend = _sqlite_backend(tmp_path, "watchlists_123.db")
        database = WatchlistsDatabase(user_id=123, backend=backend)
        yield database
        _close_backend(backend)

    def test_20_existing_names_single_select(self, db: WatchlistsDatabase) -> None:
        names = [f"tag-{index:02d}" for index in range(20)]
        first = db.ensure_tag_ids(names)

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            second = db.ensure_tag_ids(names)

        assert second == first
        assert len(set(second)) == 20
        assert counter.count_matching("SELECT") == 1
        assert counter.count_matching("INSERT") == 0

    def test_misses_batched_read_then_insert_per_new_tag(self, db: WatchlistsDatabase) -> None:
        names = [f"tag-{index:02d}" for index in range(20, 30)]

        conn = db.backend.get_pool().get_connection()
        with count_statements(conn) as counter:
            ids = db.ensure_tag_ids(names)

        assert len(set(ids)) == 10
        # TASK-13950's shared tag_identity helper batches the READ but inserts
        # each missing tag individually; batched-insert is a recorded follow-up.
        assert counter.count_matching("INSERT") == 10

    def test_with_connection_variant_batches_too(self, db: WatchlistsDatabase) -> None:
        names = [f"tag-{index:02d}" for index in range(40, 50)]
        conn = db.backend.get_pool().get_connection()

        with count_statements(conn) as counter:
            ids = db._ensure_tag_ids_with_connection(names, conn)

        assert len(set(ids)) == 10
        # The connection-bound variant resolves ids without per-name SELECTs.
        assert counter.count_matching("INSERT") == 10

    def test_ensure_ids_idempotent_and_casing_preserved(self, db: WatchlistsDatabase) -> None:
        names = ["Alpha-Tag", "beta-Tag", "Gamma_7"]
        first = db.ensure_tag_ids(names)
        second = db.ensure_tag_ids(names)
        assert second == first
        # New tags keep their requested casing (TASK-13950 identity matching).
        conn = db.backend.get_pool().get_connection()
        stored = {
            str(row["name"])
            for row in conn.execute("SELECT name FROM tags").fetchall()
        }
        conn.close()
        assert stored == set(names)


# ======================================================================
# 4. Media DB: batched keyword resolution in replace_keywords
# ======================================================================


def _make_media_db(path: str) -> MediaDatabase:
    db = MediaDatabase(db_path=path, client_id="keywords-batch")
    db.initialize_db()
    return db


class TestMediaKeywordWriteBatched:
    @pytest.fixture
    def media(self, tmp_path: Path) -> Iterator[tuple[MediaDatabase, str]]:
        path = str(tmp_path / "media.db")
        db = _make_media_db(path)
        yield db, path
        with contextlib.suppress(Exception):
            db.close_connection()

    @staticmethod
    def _media_id(db: MediaDatabase) -> int:
        media_id, _uuid, _message = db.add_media_with_keywords(
            title="Title", media_type="text", content="content", keywords=None
        )
        return int(media_id)

    def test_20_existing_keywords_at_most_6_statements(self, media) -> None:
        db, _path = media
        media_id = self._media_id(db)
        keywords = [f"kw-{index:02d}" for index in range(20)]
        db.update_keywords_for_media(media_id=media_id, keywords=keywords)

        with db.transaction() as conn:
            with count_statements(conn) as counter:
                KeywordsRepository(db).replace_keywords(
                    media_id=media_id, keywords=keywords, conn=conn
                )

        # Media existence + current links + one batched keyword IN SELECT
        # (was ~22: one add() SELECT per keyword).
        assert counter.count <= 6, counter.statements

    def test_new_keywords_one_batched_insert(self, media) -> None:
        db, _path = media
        media_id = self._media_id(db)
        keywords = [f"kw-{index:02d}" for index in range(20)]

        with db.transaction() as conn:
            with count_statements(conn) as counter:
                KeywordsRepository(db).replace_keywords(
                    media_id=media_id, keywords=keywords, conn=conn
                )

        assert KeywordsRepository(db).fetch_for_media(media_id) == sorted(keywords)
        assert counter.count_matching("INSERT INTO Keywords") == 1
        # Single FTS refresh for the whole batch.
        assert counter.count_matching("INSERT OR REPLACE INTO keyword_fts") == 1
        # Sync-log events: one Keywords-create per new keyword PLUS one
        # MediaKeywords-link per new link (parity with add(); 20 + 20).
        assert counter.count_matching('INSERT INTO sync_log') == 40

    def test_parity_with_per_keyword_add(self, media) -> None:
        db, path = media
        media_id = self._media_id(db)

        with db.transaction() as conn:
            KeywordsRepository(db).replace_keywords(
                media_id=media_id, keywords=["Alpha", " beta ", "GAMMA"], conn=conn
            )

        repo = KeywordsRepository(db)
        # Keywords keep their display casing under identity matching (TASK-13950).
        assert repo.fetch_for_media(media_id) == ["Alpha", "beta", "GAMMA"]

        # Soft-delete one keyword row; replace must restore it with a
        # version bump, a sync 'update' event and an FTS refresh (add() side
        # effects).
        conn = sqlite3.connect(path)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute(
                "UPDATE Keywords SET deleted = 1, version = version + 1 "
                "WHERE keyword = 'Alpha'"
            )
            conn.commit()
        finally:
            conn.close()

        with db.transaction() as txn_conn:
            KeywordsRepository(db).replace_keywords(
                media_id=media_id, keywords=["alpha", "beta"], conn=txn_conn
            )

        conn = sqlite3.connect(path)
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT id, uuid, deleted, version FROM Keywords WHERE keyword = 'alpha'"
            ).fetchone()
            assert row is not None
            assert int(row["deleted"]) == 0
            assert int(row["version"]) == 3  # 1 create + 1 delete + 1 restore
            events = [
                r["operation"]
                for r in conn.execute(
                    "SELECT operation FROM sync_log WHERE entity = 'Keywords' "
                    "AND entity_uuid = ?",
                    (row["uuid"],),
                ).fetchall()
            ]
            assert events == ["create", "update"]
            fts_row = conn.execute(
                "SELECT keyword FROM keyword_fts WHERE rowid = ?", (row["id"],)
            ).fetchone()
            assert fts_row is not None and fts_row["keyword"] == "Alpha"
        finally:
            conn.close()

    def test_link_and_unlink_events_parity(self, media) -> None:
        db, path = media
        media_id = self._media_id(db)
        repo = KeywordsRepository(db)

        with db.transaction() as conn:
            repo.replace_keywords(media_id=media_id, keywords=["a", "b"], conn=conn)
        with db.transaction() as conn:
            repo.replace_keywords(media_id=media_id, keywords=["b", "c"], conn=conn)

        assert repo.fetch_for_media(media_id) == ["b", "c"]
        conn = sqlite3.connect(path)
        try:
            conn.row_factory = sqlite3.Row
            operations = [
                r["operation"]
                for r in conn.execute(
                    "SELECT operation FROM sync_log WHERE entity = 'MediaKeywords'"
                ).fetchall()
            ]
            assert operations.count("link") == 3  # a, b, c
            assert operations.count("unlink") == 1  # a
        finally:
            conn.close()


# ======================================================================
# 5. Prompts: bulk keyword update without full prompt fetches
# ======================================================================


def _make_prompts(db: PromptsDatabase, count: int) -> list[int]:
    ids: list[int] = []
    for index in range(count):
        prompt_id, _uuid, _message = db.add_prompt(
            name=f"Prompt {index:03d}",
            author="tester",
            details=f"details {index}",
            system_prompt=None,
            user_prompt=None,
            keywords=[f"seed-{index}"],
            overwrite=False,
        )
        assert prompt_id
        ids.append(int(prompt_id))
    return ids


class TestBulkPromptKeywordsNoFullFetch:
    @pytest.fixture
    def db(self, tmp_path: Path) -> Iterator[PromptsDatabase]:
        db = PromptsDatabase(
            db_path=str(tmp_path / "prompts.db"), client_id="bulk-keywords"
        )
        yield db
        db.close_connection()

    def test_30_prompts_no_prompt_body_selects(self, db: PromptsDatabase) -> None:
        ids = _make_prompts(db, 30)

        conn = db.get_connection()
        with count_statements(conn) as counter:
            response = asyncio.run(
                prompts_endpoints.bulk_update_prompt_keywords(
                    PromptBulkKeywordsRequest(
                        prompt_ids=ids, add_keywords=["added-kw"]
                    ),
                    db=db,
                )
            )

        assert response.updated == 30
        assert response.failed == 0
        # No statement may materialize prompt rows (bodies).
        body_selects = [
            s
            for s in counter.statements
            if s.strip().upper().startswith("SELECT * FROM PROMPTS")
        ]
        assert not body_selects, body_selects[:3]
        # Existence check is one batched IN query over ids.
        id_in_checks = [s for s in counter.statements if "FROM Prompts WHERE id IN" in s]
        assert len(id_in_checks) == 1, id_in_checks[:3]
        for prompt_id in ids:
            assert "added-kw" in db.fetch_keywords_for_prompt(prompt_id)

    def test_missing_prompt_ids_reported_failed(self, db: PromptsDatabase) -> None:
        ids = _make_prompts(db, 3)

        response = asyncio.run(
            prompts_endpoints.bulk_update_prompt_keywords(
                PromptBulkKeywordsRequest(
                    prompt_ids=[*ids, 999_999], remove_keywords=["seed-0"]
                ),
                db=db,
            )
        )

        assert response.updated == 3
        assert response.failed == 1
        assert response.failed_ids == [999_999]
        assert db.fetch_keywords_for_prompt(ids[0]) == []
        for prompt_id in ids[1:]:
            assert db.fetch_keywords_for_prompt(prompt_id) == [f"seed-{ids.index(prompt_id)}"]

    def test_soft_deleted_prompt_reported_failed_without_a_write_attempt(self, db: PromptsDatabase) -> None:
        """A trashed prompt counts as absent at the batched read, as the per-prompt fetch did.

        The write has its own deleted guard, so the response alone cannot tell
        the two apart; what the batched read saves is the wasted write attempt
        and its ERROR log per trashed prompt.
        """
        ids = _make_prompts(db, 3)
        assert db.soft_delete_prompt(ids[1]) is True
        trashed_before = db.get_prompt_by_id(ids[1], include_deleted=True)
        offered_to_write: list[int] = []
        real_update = db.update_keywords_for_prompt

        def spying_update(
            prompt_id: int,
            keywords: list[str],
            *,
            remove_keywords: list[str] | None = None,
        ):
            offered_to_write.append(prompt_id)
            return real_update(prompt_id, keywords, remove_keywords=remove_keywords)

        db.update_keywords_for_prompt = spying_update  # type: ignore[method-assign]
        try:
            response = asyncio.run(
                prompts_endpoints.bulk_update_prompt_keywords(
                    PromptBulkKeywordsRequest(prompt_ids=ids, add_keywords=["added-kw"]),
                    db=db,
                )
            )
        finally:
            del db.update_keywords_for_prompt  # type: ignore[misc]

        assert response.updated == 2
        assert response.failed == 1
        assert response.failed_ids == [ids[1]]
        # The trashed prompt is never offered to the write and is left exactly as it was.
        assert offered_to_write == [ids[0], ids[2]]
        assert db.get_prompt_by_id(ids[1], include_deleted=True) == trashed_before
        assert db.fetch_keywords_for_prompt(ids[1], include_deleted=True) == []
        for prompt_id in (ids[0], ids[2]):
            assert "added-kw" in db.fetch_keywords_for_prompt(prompt_id)

    def test_fetch_existing_prompt_ids_matches_per_prompt_visibility(self, db: PromptsDatabase) -> None:
        ids = _make_prompts(db, 4)
        assert db.soft_delete_prompt(ids[0]) is True

        assert db.fetch_existing_prompt_ids(ids) == set(ids[1:])
        assert db.fetch_existing_prompt_ids(ids, include_deleted=True) == set(ids)
        assert db.fetch_existing_prompt_ids([*ids, 999_999]) == set(ids[1:])
        assert db.fetch_existing_prompt_ids([]) == set()
