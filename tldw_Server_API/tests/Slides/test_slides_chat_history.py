"""Live conversation text for Slides on both ChaCha backends."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Slides.slides_generator import chat_read_limit
from tldw_Server_API.app.core.Slides.standalone_html_sources import StandaloneHtmlSourceError, read_chat_source


def test_chat_read_limit_honors_larger_requests_and_projection_integer_range(monkeypatch):
    from tldw_Server_API.app.core.Slides import slides_generator

    monkeypatch.setitem(slides_generator.settings, "SLIDES_MAX_SOURCE_CHUNKS", 2)
    monkeypatch.setitem(slides_generator.settings, "TOKEN_CHAR_APPROX_DIVISOR", 3)
    assert chat_read_limit(10, enable_chunking=False) == 10
    assert chat_read_limit(10, enable_chunking=True) == 24000
    assert chat_read_limit(30000, enable_chunking=True) == 30000
    assert chat_read_limit(2**64, enable_chunking=False) == 2**31 - 2


@pytest.mark.integration
@pytest.mark.parametrize("backend_name", ["sqlite", "postgres"])
def test_bounded_conversation_text_is_all_or_nothing(backend_name, tmp_path, request, monkeypatch):
    backend = None
    if backend_name == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(":memory:" if backend else tmp_path / "chat.db", client_id="1", backend=backend)
    try:
        chat_id = db.add_conversation({"title": "Chat history"})
        for minute, content in ((3, "deleted"), (2, "late"), (1, "early ☕")):
            message_id = db.add_message(
                {
                    "conversation_id": chat_id,
                    "sender": "user",
                    "content": content,
                    "timestamp": f"2026-01-01T00:{minute:02}:00.000000Z",
                }
            )
            if minute == 3:
                db.soft_delete_message(message_id, expected_version=1)

        queries = []
        execute = db.execute_query

        def capture(sql, *args, **kwargs):
            queries.append(sql.lower())
            return execute(sql, *args, **kwargs)

        monkeypatch.setattr(db, "execute_query", capture)
        expected = "user: early ☕\nuser: late"

        def read(max_chars, owner="1"):
            return read_chat_source(chat_id, max_chars=max_chars, owner_user_id=owner, chacha_db=db)

        assert read(len(expected)) == expected
        assert len(queries) == 1
        assert "image_data" not in queries[0] and "message_images" not in queries[0]
        for budget in (1, len(expected) - 1):
            with pytest.raises(StandaloneHtmlSourceError, match="input_too_large"):
                read(budget)
        if backend:
            with pytest.raises(StandaloneHtmlSourceError, match="conversation_not_found"):
                read(len(expected), owner="2")
    finally:
        db.close_connection()
        if backend:
            backend.get_pool().close_all()
