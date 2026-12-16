"""Flashcard and chat search match plain text like the notes search box (TASK-16402).

Every word matches in any order and any form, the last word as a prefix while it
is being typed, quoted text exactly. Text that uses FTS operators keeps its meaning.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.fts_translator import uses_search_operators
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError

pytestmark = pytest.mark.integration

AS_TYPED = ("videogame n", "notes videogame", "videogames", '"videogame notes"', "note")
NOT_A_MATCH = ('"notes videogame"', "videogame zzz")


@pytest.fixture
def db(tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Yield an isolated SQLite store and close every connection afterward."""
    database = CharactersRAGDB(db_path=str(tmp_path / "as_typed.sqlite"), client_id="alice")
    yield database
    database.close_all_connections()


def _add_chat(db: CharactersRAGDB, conversation_id: str, title: str) -> None:
    db.add_conversation(
        {
            "id": conversation_id,
            "root_id": conversation_id,
            "assistant_kind": "persona",
            "assistant_id": "persona-search",
            "persona_memory_mode": "read_only",
            "title": title,
            "client_id": "alice",
        }
    )


def _say(db: CharactersRAGDB, conversation_id: str, content: str) -> str:
    message_id = db.add_message(
        {"conversation_id": conversation_id, "sender": "user", "content": content, "client_id": "alice"}
    )
    assert message_id is not None
    return message_id


def _seed(db: CharactersRAGDB) -> tuple[str, str]:
    """One flashcard and one chat titled 'videogame notes' with a design tip, plus one of each that must not match."""
    card = db.flashcard_store.add_flashcard({"front": "videogame notes", "back": "Level design tips for each game"})
    db.flashcard_store.add_flashcard({"front": "Shopping list", "back": "milk and eggs"})
    _add_chat(db, "hit", "videogame notes")
    _say(db, "hit", "Level design tips for each game.")
    _add_chat(db, "miss", "Shopping list")
    _say(db, "miss", "milk and eggs")
    return card, "hit"


def _assert_as_typed(db: CharactersRAGDB, card: str, chat: str) -> None:
    for query in AS_TYPED:
        cards = db.flashcard_store.list_flashcards(q=query)
        assert [row["uuid"] for row in cards] == [card], query
        assert db.flashcard_store.count_flashcards(q=query) == 1, query
        for search_in in (("title",), ("title", "content")):
            rows, total, _ = db.search_conversations_page(query, client_id="alice", search_in=search_in)
            assert ([row["id"] for row in rows], total) == ([chat], 1), (query, search_in)
        assert [row["id"] for row in db.search_conversations(query, client_id="alice")] == [chat], query
        assert [row["id"] for row in db.search_conversations_by_title(query)] == [chat], query
    for query in NOT_A_MATCH:
        assert db.flashcard_store.list_flashcards(q=query) == [], query
        assert db.flashcard_store.count_flashcards(q=query) == 0, query
        assert db.search_conversations_page(query, client_id="alice", search_in=("title", "content"))[1] == 0, query


def test_flashcard_and_chat_search_match_plain_text_as_typed(db: CharactersRAGDB) -> None:
    """A half-typed last word, any word order and other word forms all find the card and the chat."""
    card, chat = _seed(db)
    _assert_as_typed(db, card, chat)


def test_chat_content_search_matches_words_from_messages_as_typed(db: CharactersRAGDB) -> None:
    """Message text matches the same way: 'designs lev' finds 'Level design tips'."""
    _, chat = _seed(db)
    rows, total, _ = db.search_conversations_page("designs lev", client_id="alice", search_in=("content",))
    assert ([row["id"] for row in rows], total) == ([chat], 1)
    assert rows[0]["matched_in"] == ["content"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("videogame n", False),
        ('"videogame notes" tip', False),
        ("what's the codeword?", False),
        ("cedar-maple", False),
        ("O'Reilly", False),
        ("c++ tips", False),
        ("re: budget", False),
        ("10:30 standup", False),
        ("or and not", False),
        ("zebra*", True),
        ("title:quarterly", True),
        ("front:state", True),
        ("cedar -maple", True),
        ("-maple", True),
        ("cedar OR birch", True),
        ("cedar NOT maple", True),
        ("NEAR(cedar sidepanel, 1)", True),
        ("(cedar)", True),
        ("cedar & birch", True),
        ("cedar | birch", True),
        ("cedar <-> birch", True),
    ],
)
def test_uses_search_operators(query: str, expected: bool) -> None:
    """Plain prose, punctuation and lower-case words are plain text; FTS operators are not."""
    assert uses_search_operators(query) is expected


def test_operator_queries_keep_their_meaning(db: CharactersRAGDB) -> None:
    """Exclusion, OR and column filters still behave as FTS syntax, not as words to match."""
    card, chat = _seed(db)
    assert db.flashcard_store.list_flashcards(q="videogame -design") == []
    assert [row["uuid"] for row in db.flashcard_store.list_flashcards(q="milk OR videogame")] != []
    assert db.flashcard_store.count_flashcards(q="milk OR videogame") == 2
    assert [row["uuid"] for row in db.flashcard_store.list_flashcards(q="front:videogame")] == [card]
    assert db.search_conversations_page("shopping OR videogame", client_id="alice")[1] == 2
    assert db.search_conversations_page("title:videogame", client_id="alice")[1] == 1
    assert db.search_conversations_page("videogam*", client_id="alice")[1] == 1


REJECTED_SYNTAX = ("OR", "a AND", "NOT videogame", "*", "-", "(", ")", "^", '"', "title:", "front:", "AND OR NOT", "NEAR(")


def _search_everywhere(db: CharactersRAGDB, query: str) -> None:
    """Run ``query`` through every flashcard and chat search path."""
    db.flashcard_store.list_flashcards(q=query)
    db.flashcard_store.count_flashcards(q=query)
    for search_in in (("title",), ("title", "content")):
        db.search_conversations_page(query, client_id="alice", search_in=search_in)
    db.search_conversations(query, client_id="alice")
    db.search_conversations_by_title(query)


def _assert_rejected_syntax_is_searched_as_text(db: CharactersRAGDB) -> None:
    """Operator text the index cannot parse ('OR', 'a AND', '*') searches as text instead of failing."""
    failed = []
    for query in REJECTED_SYNTAX:
        try:
            _search_everywhere(db, query)
        except Exception as exc:  # noqa: BLE001 - report every failing query, not just the first
            failed.append((query, str(exc)[:120]))
    assert failed == []
    assert db.flashcard_store.count_flashcards(q="videogame (") == 1
    assert db.search_conversations_page("videogame (", client_id="alice")[1] == 1


def test_syntax_fts_rejects_is_searched_as_text_not_an_error(db: CharactersRAGDB) -> None:
    _seed(db)
    _assert_rejected_syntax_is_searched_as_text(db)


def _fts_sql(db: CharactersRAGDB, table: str) -> str:
    row = db.execute_query("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
    return str(row["sql"])


def test_unstemmed_search_indexes_are_rebuilt_from_live_rows_on_open(tmp_path: Path) -> None:
    """Upgrade all three indexes once, excluding deleted rows on both opens."""
    path = str(tmp_path / "legacy_chat.sqlite")
    db = CharactersRAGDB(db_path=path, client_id="alice")
    _add_chat(db, "hit", "videogame notes")
    _say(db, "hit", "Level design tips for each game.")
    doomed = _say(db, "hit", "zebrafinch running")
    assert db.soft_delete_message(doomed, expected_version=1) is True
    _add_chat(db, "gone", "bluefinch")
    gone = db.get_conversation_by_id("gone")
    assert db.soft_delete_conversation("gone", expected_version=gone["version"])
    card = db.flashcard_store.add_flashcard({"front": "bluefinch", "back": "gone"})
    assert db.flashcard_store.soft_delete_flashcard(card, expected_version=1)
    db.flashcard_store.add_flashcard({"front": "videogame notes", "back": "live"})
    conn = db.get_connection()
    conn.executescript(
        """
        DROP TABLE messages_fts;
        CREATE VIRTUAL TABLE messages_fts USING fts5(content, content='messages', content_rowid='rowid');
        INSERT INTO messages_fts(messages_fts) VALUES('rebuild');
        DROP TABLE conversations_fts;
        CREATE VIRTUAL TABLE conversations_fts USING fts5(title, content='conversations', content_rowid='rowid');
        INSERT INTO conversations_fts(conversations_fts) VALUES('rebuild');
        DROP TABLE flashcards_fts;
        CREATE VIRTUAL TABLE flashcards_fts USING fts5(
            front_search, back_search, notes_search, content='flashcards', content_rowid='id'
        );
        INSERT INTO flashcards_fts(flashcards_fts) VALUES('rebuild');
        """
    )
    db.close_all_connections()

    tables = ("messages_fts", "conversations_fts", "flashcards_fts")
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        for _ in range(2):
            reopened = CharactersRAGDB(db_path=path, client_id="alice")
            try:
                for table in tables:
                    assert "porter" in _fts_sql(reopened, table), table
                for query in ("designs", "games"):
                    assert reopened.search_conversations_page(query, client_id="alice", search_in=("content",))[1] == 1
                assert reopened.search_conversations_page("videogames", client_id="alice")[1] == 1
                assert (
                    reopened.search_conversations_page("zebrafinch", client_id="alice", search_in=("content",))[1] == 0
                )
                assert reopened.flashcard_store.count_flashcards(q="videogames") == 1
                # Public searches filter out tombstones even if they leaked into FTS.
                connection = reopened.get_connection()
                counts = (
                    connection.execute(
                        "SELECT count(*) FROM conversations_fts WHERE conversations_fts MATCH 'bluefinch'"
                    ).fetchone()[0],
                    connection.execute(
                        "SELECT count(*) FROM flashcards_fts WHERE flashcards_fts MATCH 'bluefinch'"
                    ).fetchone()[0],
                    connection.execute(
                        "SELECT count(*) FROM messages_fts WHERE messages_fts MATCH 'zebrafinch'"
                    ).fetchone()[0],
                )
                assert counts == (0, 0, 0)
            finally:
                reopened.close_all_connections()
    finally:
        logger.remove(sink)
    for table in tables:
        assert sum(f"Rebuilding {table}" in message for message in messages) == 1, table


def test_flashcard_index_uses_the_stemming_tokenizer(db: CharactersRAGDB) -> None:
    assert "porter" in _fts_sql(db, "flashcards_fts")


@pytest.mark.postgres
def test_postgres_flashcard_and_chat_search_match_plain_text_as_typed(pg_database_config: DatabaseConfig) -> None:
    """The PostgreSQL paths follow the same rules, punctuation included."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    database = CharactersRAGDB(db_path=":memory:", client_id="alice", backend=backend)
    try:
        card, chat = _seed(database)
        _assert_as_typed(database, card, chat)
        for query in ("videogame, notes!", "videogame... n"):
            assert database.flashcard_store.count_flashcards(q=query) == 1, query
            assert database.search_conversations_page(query, client_id="alice")[1] == 1, query
        assert database.search_conversations_page("shopping OR videogame", client_id="alice")[1] == 2
        _assert_rejected_syntax_is_searched_as_text(database)
    finally:
        database.close_all_connections()


@pytest.mark.postgres
def test_postgres_failed_chat_search_leaves_the_connection_usable(
    pg_database_config: DatabaseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chat search PostgreSQL rejects must not leave the shared connection in an aborted transaction."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    database = CharactersRAGDB(db_path=":memory:", client_id="alice", backend=backend)
    try:
        card, chat = _seed(database)
        store = database.conversation_store
        monkeypatch.setattr(store, "_postgres_tsquery", lambda _query: "(")  # syntax PostgreSQL rejects
        for search in (
            lambda: database.search_conversations_page("x", client_id="alice", search_in=("title", "content")),
            lambda: database.search_conversations_page("x", client_id="alice"),
            lambda: database.search_conversations("x", client_id="alice"),
            lambda: database.search_conversations_by_title("x"),
        ):
            with pytest.raises(CharactersRAGDBError):
                search()
            assert database.get_conversation_by_id(chat)["id"] == chat
        monkeypatch.undo()
        assert database.flashcard_store.count_flashcards(q="videogame") == 1
    finally:
        database.close_all_connections()
