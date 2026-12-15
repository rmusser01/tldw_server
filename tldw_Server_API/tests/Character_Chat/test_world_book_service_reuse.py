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

    # Bump the book's last_modified via a direct DB write (an external edit
    # that never touches the shared service's caches).
    with world_book_db.transaction() as conn:
        conn.execute(
            "UPDATE world_books SET last_modified = ? WHERE id = ?",
            ("2030-01-01 00:00:00", book_id),
        )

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


def test_cross_instance_entry_mutations_invalidate_shared_cache_same_second(
    world_book_db, entry_query_counter
) -> None:
    """A second WorldBookService performing entry CRUD within the same second invalidates the shared cache."""
    from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService

    book_id, character_id = _seed_book_with_entry(world_book_db)
    writer = WorldBookService(world_book_db)
    entry_query_counter.count = 0

    # Prime the shared cache via character_id and verify initial hit.
    ctx = build_world_book_prompt_context(
        [{"role": "user", "content": "tell me about the clock"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "clock tower" in ctx.text
    assert entry_query_counter.count == 1

    # 1. add_entry via second service (same second -> version bump invalidates cache).
    added_id = writer.add_entry(
        world_book_id=book_id,
        keywords=["lantern"],
        content="The brass lantern never goes out.",
        priority=10,
    )
    ctx_after_add = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "brass lantern" in ctx_after_add.text
    assert entry_query_counter.count == 2

    # 2. update_entry via second service.
    assert writer.update_entry(added_id, content="The silver lantern glows softly.") is True
    ctx_after_update = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" in ctx_after_update.text
    assert "brass lantern" not in ctx_after_update.text
    assert entry_query_counter.count == 3

    # 3. toggle_entry_enabled via second service (disable then re-enable).
    assert writer.toggle_entry_enabled(added_id) is True
    ctx_after_disable = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" not in ctx_after_disable.text
    assert entry_query_counter.count == 4

    assert writer.toggle_entry_enabled(added_id) is True
    ctx_after_reenable = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" in ctx_after_reenable.text
    assert entry_query_counter.count == 5

    # 4. bulk_update_entries via second service.
    assert writer.bulk_update_entries(book_id, [added_id], enabled=False) == 1
    ctx_after_bulk = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" not in ctx_after_bulk.text
    assert entry_query_counter.count == 6

    # Re-enable then delete_entry via second service.
    assert writer.bulk_update_entries(book_id, [added_id], enabled=True) == 1
    ctx_before_delete = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" in ctx_before_delete.text
    assert entry_query_counter.count == 7

    # 5. delete_entry via second service.
    assert writer.delete_entry(added_id) is True
    ctx_after_delete = build_world_book_prompt_context(
        [{"role": "user", "content": "light the lantern"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert "silver lantern" not in ctx_after_delete.text
    assert entry_query_counter.count == 8


def test_cross_instance_disable_and_delete_world_book_not_injected(world_book_db) -> None:
    """Disabling or deleting a book through another service must drop it even when _book_cache was warm."""
    from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        get_shared_world_book_service,
    )

    book_id, character_id = _seed_book_with_entry(world_book_db)
    shared = get_shared_world_book_service(world_book_db)
    writer = WorldBookService(world_book_db)

    # Warm BOTH _book_cache and _entry_cache via explicit world_book_ids and character_id.
    res_initial = shared.process_context(text="clock", world_book_ids=[book_id])
    assert "clock tower" in res_initial["processed_context"]

    # Disable book via second service instance -> must NOT inject via world_book_ids or character_id.
    assert writer.update_world_book(book_id, enabled=False) is True
    res_disabled = shared.process_context(text="clock", world_book_ids=[book_id])
    assert res_disabled["processed_context"] == ""
    assert res_disabled["entries_matched"] == 0
    ctx_disabled = build_world_book_prompt_context(
        [{"role": "user", "content": "clock"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert ctx_disabled.text == ""

    # Re-enable, warm caches again, then soft-delete via second service -> must NOT inject.
    assert writer.update_world_book(book_id, enabled=True) is True
    res_reenabled = shared.process_context(text="clock", world_book_ids=[book_id])
    assert "clock tower" in res_reenabled["processed_context"]

    assert writer.delete_world_book(book_id, hard_delete=False) is True
    res_deleted = shared.process_context(text="clock", world_book_ids=[book_id])
    assert res_deleted["processed_context"] == ""
    assert res_deleted["entries_matched"] == 0
    ctx_deleted = build_world_book_prompt_context(
        [{"role": "user", "content": "clock"}],
        db=world_book_db,
        character_id=character_id,
    )
    assert ctx_deleted.text == ""


def test_shared_service_registry_handles_non_weakrefable_db_double(monkeypatch) -> None:
    """get_shared_world_book_service falls back cleanly when db cannot be weakly referenced."""
    from tldw_Server_API.app.core.Character_Chat import world_book_manager
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        get_shared_world_book_service,
    )

    class _SlottedDB:
        __slots__ = ("tag",)

        def __init__(self, tag: str) -> None:
            self.tag = tag

    created: list[Any] = []

    class _StubService:
        def __init__(self, db: Any) -> None:
            self.db = db
            created.append(self)

    monkeypatch.setattr(world_book_manager, "WorldBookService", _StubService)
    db = _SlottedDB("non-weakrefable")

    first = get_shared_world_book_service(db)
    second = get_shared_world_book_service(db)

    assert isinstance(first, _StubService)
    assert isinstance(second, _StubService)
    assert first is not second
    assert len(created) == 2


def test_stamp_query_error_does_not_cache_none_stamp(world_book_db, monkeypatch) -> None:
    """A transient DB error reading fresh stamps must never poison _entry_cache_stamps with None."""
    from tldw_Server_API.app.core.Character_Chat.world_book_manager import WorldBookService
    from tldw_Server_API.app.core.Character_Chat.world_book_prompt_context import (
        get_shared_world_book_service,
    )

    book_id, _character_id = _seed_book_with_entry(world_book_db)
    shared = get_shared_world_book_service(world_book_db)
    writer = WorldBookService(world_book_db)

    # Warm cache.
    res = shared.process_context(text="clock", world_book_ids=[book_id])
    assert "clock tower" in res["processed_context"]
    assert book_id in shared._entry_cache_stamps

    # Simulate a transient stamp query failure.
    real_stamps = shared._fresh_book_last_modified_stamps
    monkeypatch.setattr(shared, "_fresh_book_last_modified_stamps", lambda _ids: None)
    _ = shared.process_context(text="clock", world_book_ids=[book_id])
    assert book_id not in shared._entry_cache_stamps

    # Mutate entry and restore stamp reads: next call must reload and observe the new entry.
    writer.add_entry(world_book_id=book_id, keywords=["compass"], content="Points true north.")
    monkeypatch.setattr(shared, "_fresh_book_last_modified_stamps", real_stamps)
    recovered = shared.process_context(text="compass", world_book_ids=[book_id])
    assert "Points true north." in recovered["processed_context"]
    assert shared._entry_cache_stamps.get(book_id) is not None
