"""Regression tests for ChaCha statement diagnostics on both database backends."""

from collections.abc import Iterator
from io import StringIO
from typing import Any, cast

import pytest
from loguru import logger

from tldw_Server_API.app.core.DB_Management import ChaChaNotes_DB as chacha
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


@pytest.fixture
def debug_output() -> Iterator[StringIO]:
    """Capture the real debug messages without changing the application's log level."""
    output = StringIO()
    sink = logger.add(output, level="DEBUG", format="{level} {message} {extra}")
    try:
        yield output
    finally:
        logger.remove(sink)


@pytest.mark.unit
def test_disabled_debug_does_not_render_parameters(quiz_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch) -> None:
    """A disabled sink must not pay to format the bound BLOB or mapping."""
    rendered = []

    class Blob(bytes):
        def __repr__(self) -> str:
            rendered.append(True)
            return "rendered"

        def __str__(self) -> str:
            rendered.append(True)
            return "rendered"

    monkeypatch.setattr(chacha.logger, "debug", lambda *args, **kwargs: None)
    data = Blob(b"image")
    quiz_db.execute_query("CREATE TEMP TABLE blob_probe (value BLOB)", script=True)
    assert quiz_db.execute_query("SELECT ?", (data,)).fetchone()[0] == data
    assert quiz_db.execute_query("SELECT :data", {"data": data}).fetchone()[0] == data
    quiz_db.execute_many("INSERT INTO blob_probe VALUES (?)", [(data,)])
    assert not rendered


@pytest.mark.unit
def test_literal_sql_and_parameter_names_stay_out_of_debug_logs(
    quiz_db: CharactersRAGDB, debug_output: StringIO
) -> None:
    """Scripts, batches and named arguments may themselves contain private text."""
    quiz_db.execute_query("CREATE TEMP TABLE example (value TEXT DEFAULT 'private-default')", script=True)
    quiz_db.execute_many("INSERT INTO example VALUES ('private-batch' || ?)", [("private-value",)])
    quiz_db.execute_query("SELECT :private_name", {"private_name": "private-named"})
    quiz_db.execute_query("SELECT ?", ("private-hidden",), log_params=False)
    output = debug_output.getvalue()
    assert "private-" not in output
    assert "private_name" not in output
    assert "parameter_count=1" in output
    assert "parameter_count=[redacted]" in output


def _exercise_content(db: CharactersRAGDB, output: StringIO) -> None:
    """Use the application stores so each driver's parameter preparation is covered."""
    owner = "910001"
    character = db.add_character_card({"name": "Test character"})
    conversation = db.add_conversation({"character_id": character, "title": "Conversation"})
    persona = db.create_persona_profile({"user_id": owner, "name": "Test persona", "mode": "session_scoped"})
    entry = db.add_persona_memory_entry(
        {"persona_id": persona, "user_id": owner, "memory_type": "summary", "content": "fixture-memory"}
    )
    message = db.add_message(
        {
            "conversation_id": conversation,
            "sender": "assistant",
            "content": "fixture-message",
            "images": [{"data": b"fixture-image", "mime": "image/png"}],
        }
    )
    assert message is not None
    saved = db.get_message_by_id(message)
    assert saved["content"] == "fixture-message"
    assert saved["images"][0]["image_data"] == b"fixture-image"
    assert db.get_persona_memory_entry_by_id(entry_id=entry, user_id=owner)["content"] == "fixture-memory"
    # Some stores write directly on the transaction connection. Exercise the
    # query facade with the same content on each driver as well.
    assert db.execute_query(
        "SELECT id FROM messages WHERE content = ? AND image_data = ?",
        ("fixture-message", b"fixture-image"),
    ).fetchone()
    assert db.execute_query("SELECT id FROM persona_memory_entries WHERE content = ?", ("fixture-memory",)).fetchone()
    assert db.update_persona_memory_entry(
        entry_id=entry, user_id=owner, persona_id=persona, update_data={"content": "fixture-recall"}
    )
    assert db.update_message(message, {"content": "fixture-edit"}, expected_version=saved["version"])
    assert db.soft_delete_message(message, expected_version=saved["version"] + 1)
    assert db.soft_delete_persona_memory_entry(entry_id=entry, user_id=owner)
    assert "Executing SQL" in output.getvalue()
    assert "fixture-" not in output.getvalue()


@pytest.mark.integration
def test_sqlite_content_logs(quiz_db: CharactersRAGDB, debug_output: StringIO) -> None:
    _exercise_content(quiz_db, debug_output)


@pytest.mark.integration
@pytest.mark.postgres
def test_postgres_content_logs(pg_database_config: DatabaseConfig, debug_output: StringIO) -> None:
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = CharactersRAGDB(db_path=":memory:", client_id="910001", backend=backend)
    try:
        _exercise_content(db, debug_output)
    finally:
        db.close_all_connections()


@pytest.mark.unit
@pytest.mark.parametrize("batch", [False, True])
def test_sqlite_failure_logs_omit_statement_text(quiz_db: CharactersRAGDB, debug_output: StringIO, batch: bool) -> None:
    """Even when the driver reports a SQL error, don't reprint the statement."""
    statement = "INSERT INTO missing VALUES ('fixture-literal', ?)"
    with pytest.raises(chacha.CharactersRAGDBError):
        if batch:
            quiz_db.execute_many(statement, [(1,)])
        else:
            quiz_db.execute_query(statement, (1,))
    quiz_db.execute_query("CREATE TEMP TABLE unique_probe (id INTEGER PRIMARY KEY, label TEXT)", script=True)
    quiz_db.execute_query("INSERT INTO unique_probe VALUES (1, 'seed')")
    conflict_statement = "INSERT INTO unique_probe VALUES (1, 'fixture-integrity-literal' || ?)"
    with pytest.raises(chacha.ConflictError):
        if batch:
            quiz_db.execute_many(conflict_statement, [("dup",)])
        else:
            quiz_db.execute_query(conflict_statement, ("dup",))
    output = debug_output.getvalue()
    assert "fixture-literal" not in output
    assert "fixture-integrity-literal" not in output


@pytest.mark.unit
def test_scalar_params_log_count_one_without_secret_length(
    quiz_db: CharactersRAGDB, debug_output: StringIO
) -> None:
    """Non-container scalar params must log parameter_count=1 rather than len(secret)."""
    secret = "secret-scalar-value-1234567890"
    with pytest.raises(chacha.CharactersRAGDBError):
        quiz_db.execute_query("SELECT ?", cast(Any, secret))
    output = debug_output.getvalue()
    assert "parameter_count=1" in output
    assert f"parameter_count={len(secret)}" not in output
    assert secret not in output
