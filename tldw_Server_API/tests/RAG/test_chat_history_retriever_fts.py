"""Contract tests for the chat-history evidence search (TASK-13516, Batch 4 Stage 1).

``search_chat_history`` is a substring search over message content. It must keep
finding partial words, and it must keep working on a database that has no
``messages_fts`` index: the retriever hands it an executor that swallows query
errors and returns nothing, so an index-only implementation would return an
empty result, not an exception, and drop chat history silently.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.chacha.chat_history_queries import (
    search_chat_history,
)

pytestmark = [pytest.mark.unit, pytest.mark.performance]


def _executor_for(db: CharactersRAGDB):
    conn = db.get_connection()

    def execute(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        cursor = conn.execute(sql, params)
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    return execute, conn


def _seed(db: CharactersRAGDB) -> dict[str, str]:
    """Three conversations; distinctive message content per conversation."""
    ids: dict[str, str] = {}
    specs = {
        "alpha": ["the quarterly budget review met its target",
                  "unrelated filler about weather"],
        "beta": ["quarterly budget review appeared again here"],
        "qa": ["quarterly budget review inside saved knowledge QA"],
    }
    for name, contents in specs.items():
        conv_id = db.add_conversation(
            {
                "title": f"Conv {name}",
                "root_id": None,
            }
        )
        ids[name] = conv_id
        for content in contents:
            db.add_message(
                {
                    "conversation_id": conv_id,
                    "sender": "user",
                    "content": content,
                }
            )
        if name == "qa":
            conn = db.get_connection()
            conn.execute(
                "UPDATE conversations SET source = 'knowledge_qa' WHERE id = ?", (conv_id,)
            )
            conn.commit()
    return ids


@pytest.fixture
def db(tmp_path: Path):
    db = CharactersRAGDB(db_path=str(tmp_path / "history.db"), client_id="1", owner_user_id="1")
    try:
        yield db
    finally:
        db.close_all_connections()


def test_matching_messages_returned_without_saved_qa_newest_first(db) -> None:
    _seed(db)
    execute, _conn = _executor_for(db)

    rows = search_chat_history(execute, "quarterly budget review", db_adapter=db, limit=10)

    # knowledge_qa conversation excluded; both matching messages returned,
    # newest-first by timestamp.
    assert len(rows) == 2
    assert all("quarterly budget review" in row["content"] for row in rows)
    assert rows[0]["timestamp"] >= rows[1]["timestamp"]


def test_part_of_a_word_matches(db) -> None:
    _seed(db)
    execute, _conn = _executor_for(db)

    rows = search_chat_history(execute, "quarter", db_adapter=db, limit=10)

    assert len(rows) == 2
    assert all("quarter" in row["content"] for row in rows)


def _database_without_the_index(path: Path) -> None:
    """A chat database with the plain tables and no ``messages_fts``."""
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE character_cards (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute(
            "CREATE TABLE conversations ("
            " id INTEGER PRIMARY KEY, character_id INTEGER, title TEXT,"
            " source TEXT DEFAULT '', deleted INTEGER DEFAULT 0)"
        )
        conn.execute(
            "CREATE TABLE messages ("
            " id INTEGER PRIMARY KEY, conversation_id INTEGER, content TEXT, sender TEXT,"
            " timestamp TEXT, deleted INTEGER DEFAULT 0)"
        )
        conn.execute("INSERT INTO conversations (id, title) VALUES (1, 'Conv')")
        conn.execute(
            "INSERT INTO messages (conversation_id, content, sender, timestamp)"
            " VALUES (1, 'talk about retrieval here', 'user', '2026-01-01')"
        )


def test_database_without_the_index_still_returns_substring_matches(tmp_path: Path) -> None:
    path = tmp_path / "no-fts.db"
    _database_without_the_index(path)

    def swallowing_executor(sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        # The contract of BaseRetriever._execute_query: a failed query returns [].
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(sql, params).fetchall()]
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    rows = search_chat_history(swallowing_executor, "retriev", limit=10)

    assert [row["content"] for row in rows] == ["talk about retrieval here"]


async def test_retriever_without_the_index_still_finds_chat_history(tmp_path: Path) -> None:
    """Through the retriever itself, with its real error-swallowing executor."""
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
        ChatHistoryRetriever,
        DataSource,
    )

    path = tmp_path / "no-fts.db"
    _database_without_the_index(path)

    documents = await ChatHistoryRetriever(str(path)).retrieve("retrieval")

    assert [document.source for document in documents] == [DataSource.CHAT_HISTORY]
    assert documents[0].content.endswith("talk about retrieval here")
