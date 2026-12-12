"""A driver error in the outbox write fails only that save, as any ChaChaNotes error does (#3182).

The completion save writes each row and its outbox row in one transaction, and
handles a ``CharactersRAGDBError`` from it by rolling both back, logging, and
answering without that row (decision 20: Sync never fails the reply). The
outbox store used to let the driver's own error (``sqlite3.Error``, or the
backend's ``DatabaseError``) escape instead, so a non-streamed reply became a
500 after the provider had already run, and a stream lost its finalizer. The
store now raises ``CharactersRAGDBError`` for it.

The fault is a trigger that makes SQLite refuse the outbox row of the
assistant's message, so the error comes from the driver inside the real
``enqueue``. The store tests cover the same wrapping on PostgreSQL.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import (
    REPLY,
    _complete,
    _conversation_id,
    _outbox,
    _rows,
    wait_for_inline_drain,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import (
    _inline_drain_settled as _inline_drain_settled,
)
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import chat_db as chat_db
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import client as client
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import inline_drains as inline_drains
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import provider as provider
from tldw_Server_API.tests.Sync.test_sync_v2_unversioned_completion_save import sync_profile as sync_profile

pytestmark = pytest.mark.integration


def _refuse_the_assistants_outbox_row(db: CharactersRAGDB) -> None:
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER sync_outbox_refuses_assistant BEFORE INSERT ON sync_outbox "
            "WHEN (SELECT sender FROM messages WHERE id = NEW.object_id) = 'assistant' "
            "BEGIN SELECT RAISE(ABORT, 'disk I/O error'); END"
        )


@pytest.mark.parametrize("chat_db", ["sqlite"], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
def test_a_driver_error_in_the_outbox_write_rolls_back_that_row_and_the_reply_still_succeeds(
    client: TestClient, chat_db: CharactersRAGDB, inline_drains: list[dict[str, Any]], stream: bool
) -> None:
    _refuse_the_assistants_outbox_row(chat_db)

    response = _complete(client, stream=stream)

    assert response.status_code == 200, response.text
    assert REPLY in response.text
    if stream:
        assert response.text.rstrip().endswith("data: [DONE]")
    # The save went on to its end, where the inline drain starts; a raw error used to skip it in the stream.
    # The reply doesn't wait for the drain, so let it finish before counting.
    wait_for_inline_drain()
    assert len(inline_drains) == 1
    conversation_id = _conversation_id(response)
    # The assistant's row rolled back with its outbox row; the rows before it are saved and enqueued.
    rows = _rows(chat_db, conversation_id)
    assert [row["sender"] for row in rows if row["sender"] == "assistant"] == []
    assert any(row["sender"] == "user" for row in rows)
    assert {object_id for _, object_id, _ in _outbox(chat_db)} == {conversation_id, *(row["id"] for row in rows)}
