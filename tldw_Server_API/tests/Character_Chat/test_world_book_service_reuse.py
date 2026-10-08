"""WorldBookService reuse and entry-cache invalidation contracts (perf Batch 2 Stage 5)."""

from __future__ import annotations

import random
from typing import Any

import pytest

from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
    build_recent_world_book_scan_text,
    build_world_book_prompt_context,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


@pytest.fixture
def world_book_db(tmp_path):
    db = CharactersRAGDB(tmp_path / "world-book-reuse.db", client_id="reuse-client")
    try:
        yield db
    finally:
        db.close_all_connections()


def _seed_book_with_entry(db: CharactersRAGDB) -> tuple[int, int]:
    """Seed one character with one attached book containing a keyword entry."""
    from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService

    service = WorldBookService(db)
    character_id = db.add_character_card({"name": "Reuse character"})
    book_id = service.create_world_book("Reuse book")
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO world_book_entries (world_book_id, keywords, content, priority) "
            "VALUES (?, ?, ?, ?)",
            (book_id, '["clock"]', "The clock tower rings at midnight.", 5),
        )
    assert service.attach_to_character(book_id, character_id).success is True
    return int(book_id), int(character_id)


class _EntryQueryCounter:
    """Wrap db.execute_query and count queries that read world book entries."""

    def __init__(self, db: CharactersRAGDB) -> None:
        self.db = db
        self.count = 0
        self._original = db.execute_query
        db.execute_query = self._execute_query  # type: ignore[method-assign]

    def _execute_query(self, query: Any, params: Any = (), **kwargs: Any) -> Any:
        if "world_book_entries" in str(query):
            self.count += 1
        return self._original(query, params, **kwargs)

    def uninstall(self) -> None:
        try:
            del self.db.execute_query  # type: ignore[attr-defined]
        except AttributeError:
            pass


@pytest.fixture
def entry_query_counter(world_book_db):
    counter = _EntryQueryCounter(world_book_db)
    yield counter
    counter.uninstall()


def test_world_book_service_reused_across_turns(world_book_db, entry_query_counter) -> None:
    _book_id, character_id = _seed_book_with_entry(world_book_db)
    entry_query_counter.count = 0

    messages = [{"role": "user", "content": "tell me about the clock"}]
    contexts = [
        build_world_book_prompt_context(messages, db=world_book_db, character_id=character_id)
        for _ in range(3)
    ]

    assert all("clock tower" in context.text for context in contexts)
    # Three consecutive turns must perform exactly one world-book entry load.
    assert entry_query_counter.count == 1


def test_shared_service_registry_returns_same_instance(tmp_path) -> None:
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        get_shared_world_book_service,
    )

    db_a = CharactersRAGDB(tmp_path / "registry-a.db", client_id="registry-a")
    db_b = CharactersRAGDB(tmp_path / "registry-b.db", client_id="registry-b")
    try:
        service_a = get_shared_world_book_service(db_a)
        assert service_a is get_shared_world_book_service(db_a)
        assert service_a is not get_shared_world_book_service(db_b)
    finally:
        db_a.close_all_connections()
        db_b.close_all_connections()


def test_book_edit_invalidates_entry_cache(world_book_db, entry_query_counter) -> None:
    book_id, character_id = _seed_book_with_entry(world_book_db)
    entry_query_counter.count = 0
    messages = [{"role": "user", "content": "tell me about the clock"}]

    first = build_world_book_prompt_context(messages, db=world_book_db, character_id=character_id)
    assert "clock tower" in first.text
    assert entry_query_counter.count == 1

    # Bump the book's last_modified (external edit) so the next per-turn book
    # query observes new book metadata.
    with world_book_db.transaction() as conn:
        conn.execute(
            "UPDATE world_books SET last_modified = ? WHERE id = ?",
            ("2030-01-01 00:00:00", book_id),
        )
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        get_shared_world_book_service,
    )

    service = get_shared_world_book_service(world_book_db)
    service._book_cache.pop(book_id, None)

    second = build_world_book_prompt_context(messages, db=world_book_db, character_id=character_id)
    assert "clock tower" in second.text
    # Entry rows must be refetched because the book changed.
    assert entry_query_counter.count == 2


def _reference_scan_text(messages: list[dict[str, Any]], window_chars: int) -> str:
    """Verbatim copy of the pre-optimization implementation (full join)."""
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not content:
            continue
        parts.append(content if isinstance(content, str) else str(content))
    recent = " ".join(parts)
    if window_chars <= 0:
        return recent
    return recent[-window_chars:]


def test_scan_window_matches_old_impl() -> None:
    rng = random.Random(20261007)
    roles = ["user", "assistant", "system", "tool", "USER"]
    for _ in range(300):
        message_count = rng.randint(0, 25)
        messages = [
            {
                "role": rng.choice(roles),
                "content": "".join(
                    rng.choice("abcdefg hijklmnop qrstuvwxyz") for _ in range(rng.randint(0, 40))
                ),
            }
            for _ in range(message_count)
        ]
        window_chars = rng.choice([0, -5, 1, 7, 64, 200, 1000])
        expected = _reference_scan_text(messages, window_chars)
        assert (
            build_recent_world_book_scan_text(messages, window_chars=window_chars) == expected
        ), (messages, window_chars)


def test_scan_window_skips_non_string_and_empty_content() -> None:
    messages = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": None},
        {"role": "user", "content": ["list ", {"text": "parts"}]},
        {"role": "user", "content": "tail"},
    ]
    assert build_recent_world_book_scan_text(messages) == "list  parts tail"
