"""Chatbooks import decides a conversation conflict by the chat's id (decision 42, W5-3).

Before this, a chat was a conflict whenever a local chat had the same title, unless
the archive was 1.1 or later and the chat's id was already local. Default exports are
1.0.0, so a different chat that happened to share a title (a server-assigned title, a
voice fallback title from another device) was skipped or renamed. Now a chat that
carries an id conflicts only with the local chat of that id; title matching is kept
for chats without one.

Imported chats get new local ids, so the id alone cannot tell that an archive was
imported before. When no local chat has the archive chat's id, a live local chat
with the same title and the same messages (role, text and bundled images, in order) is taken to be
an earlier import of it, and the conflict policy applies; same-title chats with
other messages still import beside each other. A chat the same import wrote or
already matched is never taken for an earlier import, so one archive's twin chats
both import, and one local chat stands for one archive chat at most.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentItem,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration

CLIENT_ID = "1"
SHARED_TITLE = "New chat"


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def open_db(request, tmp_path):
    """Open the shared test database as a given owner (one file, or one PostgreSQL schema)."""
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    opened: list[CharactersRAGDB] = []

    def _open(client_id: str) -> CharactersRAGDB:
        db = CharactersRAGDB(tmp_path / "chatbook-conflicts.db", client_id=client_id, backend=backend)
        opened.append(db)
        return db

    try:
        yield _open
    finally:
        for db in opened:
            db.close_all_connections()
        if backend:
            backend.get_pool().close_all()


@pytest.fixture
def service(open_db):
    return ChatbookService(user_id=CLIENT_ID, db=open_db(CLIENT_ID))


def _import_one_chat(
    service: ChatbookService,
    tmp_path: Path,
    payload: dict,
    *,
    version: ChatbookVersion,
    resolution: ConflictResolution,
    item_id: str = "item-1",
) -> ImportJob:
    """Import one conversation payload from a one-item archive and return the job."""
    conv_dir = tmp_path / "extract" / "content" / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    file_path = f"content/conversations/conversation_{item_id}.json"
    (tmp_path / "extract" / file_path).write_text(json.dumps(payload), encoding="utf-8")
    manifest = ChatbookManifest(version=version, name="Conflicts", description="Conflict fixture")
    manifest.content_items.append(
        ContentItem(id=item_id, type=ContentType.CONVERSATION, title=payload.get("name", ""), file_path=file_path)
    )
    job = ImportJob(job_id="conflicts", user_id=CLIENT_ID, status=ImportStatus.IN_PROGRESS, chatbook_path="local")
    service._import_conversations(tmp_path / "extract", manifest, [item_id], resolution, False, job)
    return job


def _import_chats(
    service: ChatbookService,
    tmp_path: Path,
    payloads: list[dict],
    *,
    version: ChatbookVersion,
    resolution: ConflictResolution,
    conversation_id_map: dict[str, str] | None = None,
) -> ImportJob:
    """Import several conversation payloads from one archive, keyed by chat id as exports are.

    A payload without an id gets an archive-local key, as a hand-built 1.0 archive might.
    """
    conv_dir = tmp_path / "extract" / "content" / "conversations"
    conv_dir.mkdir(parents=True, exist_ok=True)
    manifest = ChatbookManifest(version=version, name="Conflicts", description="Conflict fixture")
    keys = [payload.get("id") or f"item-{index}" for index, payload in enumerate(payloads)]
    for key, payload in zip(keys, payloads, strict=True):
        file_path = f"content/conversations/conversation_{key}.json"
        (tmp_path / "extract" / file_path).write_text(json.dumps(payload), encoding="utf-8")
        manifest.content_items.append(
            ContentItem(id=key, type=ContentType.CONVERSATION, title=payload["name"], file_path=file_path)
        )
    job = ImportJob(job_id="conflicts", user_id=CLIENT_ID, status=ImportStatus.IN_PROGRESS, chatbook_path="local")
    service._import_conversations(
        tmp_path / "extract",
        manifest,
        keys,
        resolution,
        False,
        job,
        conversation_id_map=conversation_id_map,
    )
    return job


def _chat(title: str, body: str, *, chat_id: str | None = None, messages: list[dict] | None = None) -> dict:
    payload = {
        "name": title,
        "neutral_chat": True,
        "character_id": None,
        "messages": [{"id": "message-1", "role": "user", "content": body}] if messages is None else messages,
    }
    if chat_id is not None:
        payload["id"] = chat_id
    return payload


def _exported_messages(*turns: tuple[str, str]) -> list[dict]:
    """Messages as an export writes them: ids, parent links and timestamps in order."""
    return [
        {
            "id": f"archive-message-{index}",
            "parent_message_id": f"archive-message-{index - 1}" if index else None,
            "role": role,
            "content": content,
            "timestamp": f"2026-12-01T10:00:0{index}.000Z",
        }
        for index, (role, content) in enumerate(turns)
    ]


def _add_local_chat(db: CharactersRAGDB, title: str, *turns: tuple[str, str]) -> str:
    conversation_id = db.add_conversation({"title": title, "character_id": None})
    for role, content in turns:
        db.add_message({"conversation_id": conversation_id, "sender": role, "content": content})
    return conversation_id


def _local_titles(service: ChatbookService) -> list[str]:
    return sorted(row["title"] for row in service.db.get_conversations_for_user(CLIENT_ID))


def _count_message_fetches(service: ChatbookService, monkeypatch) -> list[str]:
    """Record each chat whose messages the store is asked for."""
    store = service.db.message_store
    fetch = store.get_messages_for_conversation
    fetched: list[str] = []

    def counting_fetch(conversation_id, *args, **kwargs):
        fetched.append(conversation_id)
        return fetch(conversation_id, *args, **kwargs)

    monkeypatch.setattr(store, "get_messages_for_conversation", counting_fetch)
    return fetched


TURNS = (("user", "Plan the trip to Lisbon"), ("assistant", "Here is a three-day plan."))


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
@pytest.mark.parametrize("resolution", [ConflictResolution.SKIP, ConflictResolution.RENAME])
def test_a_chat_with_another_id_imports_beside_a_local_chat_with_the_same_title(
    service, tmp_path, version, resolution
):
    service.db.add_conversation({"title": SHARED_TITLE, "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat(SHARED_TITLE, "Written on the other device", chat_id="remote-chat-1"),
        version=version,
        resolution=resolution,
    )

    assert (job.successful_items, job.skipped_items, job.failed_items) == (1, 0, 0), job.warnings
    # Both chats keep the title they were given; neither is renamed.
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
def test_a_chat_whose_id_is_local_conflicts_even_under_another_title(service, tmp_path, version):
    service.db.add_conversation({"id": "shared-chat", "title": "Renamed here", "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat("Original title", "The archived text", chat_id="shared-chat"),
        version=version,
        resolution=ConflictResolution.SKIP,
    )

    assert (job.successful_items, job.skipped_items) == (0, 1)
    assert any("Divergent content detected for canonical conversation ID shared-chat" in w for w in job.warnings)
    assert _local_titles(service) == ["Renamed here"]


def test_a_chat_without_an_id_still_conflicts_by_title(service, tmp_path):
    service.db.add_conversation({"title": SHARED_TITLE, "character_id": None})

    job = _import_one_chat(
        service,
        tmp_path,
        _chat(SHARED_TITLE, "An older archive without chat ids"),
        version=ChatbookVersion.V1,
        resolution=ConflictResolution.SKIP,
    )

    assert (job.successful_items, job.skipped_items) == (0, 1)
    assert _local_titles(service) == [SHARED_TITLE]


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
def test_importing_the_same_archive_twice_skips_the_second_copy(service, tmp_path, version):
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))

    first = _import_one_chat(service, tmp_path, archive, version=version, resolution=ConflictResolution.SKIP)
    second = _import_one_chat(service, tmp_path, archive, version=version, resolution=ConflictResolution.SKIP)

    assert (first.successful_items, first.skipped_items) == (1, 0), first.warnings
    assert (second.successful_items, second.skipped_items) == (0, 1), second.warnings
    assert _local_titles(service) == [SHARED_TITLE]


def test_a_second_import_of_the_same_archive_follows_rename(service, tmp_path):
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))

    _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)
    second = _import_one_chat(
        service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.RENAME
    )

    assert (second.successful_items, second.skipped_items) == (1, 0), second.warnings
    assert _local_titles(service) == [SHARED_TITLE, f"{SHARED_TITLE} (1)"]


def test_role_case_and_trailing_whitespace_do_not_hide_a_reimport(service, tmp_path):
    _add_local_chat(service.db, SHARED_TITLE, *TURNS)
    archive = _chat(
        SHARED_TITLE,
        "",
        chat_id="remote-chat-1",
        messages=_exported_messages(("User", "Plan the trip to Lisbon  \n"), ("assistant", "Here is a three-day plan.")),
    )

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (0, 1), job.warnings


@pytest.mark.parametrize(
    "local_turns, archive_turns",
    [
        pytest.param((("user", "Hello from this device"),), (("user", "Hello from the phone"),), id="other-text"),
        pytest.param((("user", "Hello"),), (("assistant", "Hello"),), id="other-role"),
        pytest.param(TURNS, TURNS[:1], id="fewer-messages"),
        pytest.param((), (), id="both-empty"),
    ],
)
def test_same_title_chats_with_other_messages_import_side_by_side(service, tmp_path, local_turns, archive_turns):
    _add_local_chat(service.db, SHARED_TITLE, *local_turns)
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*archive_turns))

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (1, 0), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


def test_an_archive_chat_edited_after_its_first_import_imports_as_new(service, tmp_path):
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))
    _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)
    edited = _chat(
        SHARED_TITLE,
        "",
        chat_id="remote-chat-1",
        messages=_exported_messages(*TURNS, ("user", "Add a day in Sintra")),
    )

    job = _import_one_chat(service, tmp_path, edited, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    # No local chat has the archive's id, so there is no divergence check: the
    # edited chat is a different chat from the earlier copy and is kept beside it.
    assert (job.successful_items, job.skipped_items) == (1, 0), job.warnings
    assert not any("Divergent" in warning for warning in job.warnings)
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("primary", [True, False])
def test_reimport_compares_image_content(service: ChatbookService, tmp_path: Path, primary: bool) -> None:
    """Identical words with different images are distinct, but a repeat stays idempotent."""
    image = tmp_path / "extract" / "picture.png"
    image.parent.mkdir(exist_ok=True)
    chat = _chat(SHARED_TITLE, "Look at this", chat_id="archive-a")
    chat["messages"][0]["attachments"] = [
        {"type": "image", "mime_type": "image/png", "file_path": image.name, "primary": primary}
    ]
    image.write_bytes(b"first")
    first = _import_one_chat(service, tmp_path, chat, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)
    assert first.successful_items == 1, first.warnings

    chat["id"] = "archive-b"
    image.write_bytes(b"other")
    second = _import_one_chat(service, tmp_path, chat, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)
    assert (second.successful_items, second.skipped_items) == (1, 0), second.warnings

    repeat = _import_one_chat(service, tmp_path, chat, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)
    assert (repeat.successful_items, repeat.skipped_items) == (0, 1), repeat.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("chat_id", ["remote-chat-1", None])
def test_another_owners_identical_chat_is_not_a_reimport(open_db, service, tmp_path, chat_id: str | None):
    """Neither canonical nor legacy title matches may skip a different owner's chat."""
    _add_local_chat(open_db("2"), SHARED_TITLE, *TURNS)
    archive = _chat(SHARED_TITLE, "", chat_id=chat_id, messages=_exported_messages(*TURNS))

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (1, 0), job.warnings
    assert _local_titles(service) == [SHARED_TITLE]


@pytest.mark.parametrize("kind", ["note", "conversation"])
def test_exact_import_title_candidates_read_only_live_ids(service, monkeypatch, kind):
    db = service.db
    title = 'Notes: "item" (1) + 100%_done'
    if kind == "note":
        lookup = service._get_note_by_title
        item_id = db.add_note(title, "Large body" * 1000)
    else:
        lookup = service._get_conversation_by_name
        item_id = _add_local_chat(db, title)

    statements = []
    execute = db.execute_query

    def record(sql, *args, **kwargs):
        statements.append(" ".join(sql.lower().split()))
        return execute(sql, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(db, "execute_query", record)
        for candidate in ("Other", title + " (1)", title + " (2)"):
            assert lookup(candidate) is None
        found = lookup(title)
        assert found and found["id"] == item_id
        assert "content" not in found

    reads = [sql for sql in statements if f"from {kind}s " in sql]
    assert len(reads) == 4
    for sql in reads:
        assert "title =" in sql and "limit" in sql
        assert "content" not in sql and "*" not in sql and "match" not in sql
    assert not any("fts" in sql for sql in statements)
    if kind == "note":
        assert db.delete_note(item_id)
    else:
        assert db.soft_delete_conversation(item_id, expected_version=1)
    assert lookup(title) is None


def test_an_import_without_a_title_match_reads_no_messages(service, tmp_path, monkeypatch):
    _add_local_chat(service.db, "Something else", *TURNS)
    fetched = _count_message_fetches(service, monkeypatch)
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert job.successful_items == 1, job.warnings
    assert fetched == []


def test_only_the_twenty_most_recent_same_title_chats_are_compared(service, tmp_path, monkeypatch):
    earliest = _add_local_chat(service.db, SHARED_TITLE, *TURNS)
    time.sleep(0.01)  # Every later chat is more recently modified than the matching one.
    for index in range(20):
        _add_local_chat(service.db, SHARED_TITLE, ("user", f"Unrelated chat {index}"))
    fetched = _count_message_fetches(service, monkeypatch)
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    # The matching chat is the 21st most recent, past the cap, so it is not
    # compared and the archive chat imports as new.
    assert len(fetched) == 20 and earliest not in fetched
    assert (job.successful_items, job.skipped_items) == (1, 0), job.warnings


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
@pytest.mark.parametrize("resolution", [ConflictResolution.SKIP, ConflictResolution.RENAME])
def test_two_archive_chats_with_the_same_title_and_messages_both_import(service, tmp_path, version, resolution):
    """A chat this import created is not an earlier import of the next archive chat.

    Two chats that share a server-assigned title and a greeting are still two chats:
    whatever the fingerprint leaves out (settings, character, attachments) differs.
    """
    twins = [
        _chat(SHARED_TITLE, "", chat_id=f"archive-chat-{n}", messages=_exported_messages(("assistant", "Hi, I'm Alice!")))
        for n in (1, 2)
    ]

    job = _import_chats(service, tmp_path, twins, version=version, resolution=resolution)

    assert (job.successful_items, job.skipped_items) == (2, 0), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


def test_reimporting_an_archive_with_twin_chats_skips_each_once(service, tmp_path):
    twins = [_chat(SHARED_TITLE, "", chat_id=f"archive-chat-{n}", messages=_exported_messages(*TURNS)) for n in (1, 2)]
    _import_chats(service, tmp_path, twins, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    job = _import_chats(service, tmp_path, twins, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (0, 2), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


def test_one_local_copy_is_the_earlier_import_of_one_archive_chat_only(service, tmp_path):
    _add_local_chat(service.db, SHARED_TITLE, *TURNS)
    twins = [_chat(SHARED_TITLE, "", chat_id=f"archive-chat-{n}", messages=_exported_messages(*TURNS)) for n in (1, 2)]

    job = _import_chats(service, tmp_path, twins, version=ChatbookVersion.V1, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (1, 1), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
def test_a_local_chat_that_another_archive_chat_carries_by_id_is_not_a_reimport(service, tmp_path, version):
    """The archive chat with the local id owns that local chat, wherever it sits in the archive."""
    local_id = _add_local_chat(service.db, SHARED_TITLE, *TURNS)
    twin = _chat(SHARED_TITLE, "", chat_id="archive-twin", messages=_exported_messages(*TURNS))
    same_chat = _chat(SHARED_TITLE, "", chat_id=local_id, messages=_exported_messages(*TURNS))

    job = _import_chats(service, tmp_path, [twin, same_chat], version=version, resolution=ConflictResolution.SKIP)

    assert (job.successful_items, job.skipped_items) == (1, 1), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize("version", [ChatbookVersion.V1, ChatbookVersion.V1_1])
def test_a_changed_fork_keeps_its_parent_when_the_parent_was_imported_before(service, tmp_path, version):
    """A fork that imports links to the local chat its skipped parent matched, as when the
    parent's id is local, and to the matched message it was forked from."""
    parent = _chat("Trip", "", chat_id="archive-parent", messages=_exported_messages(*TURNS))
    fork = {
        **_chat("Trip (fork)", "", chat_id="archive-fork", messages=_exported_messages(*TURNS, ("user", "Porto instead"))),
        "parent_conversation_id": "archive-parent",
        "root_id": "archive-parent",
        "forked_from_message_id": "archive-message-1",
    }
    first_map: dict[str, str] = {}
    _import_chats(
        service, tmp_path, [parent, fork], version=version, resolution=ConflictResolution.SKIP,
        conversation_id_map=first_map,
    )
    local_parent = first_map["archive-parent"]
    changed_fork = {**fork, "messages": _exported_messages(*TURNS, ("user", "Porto instead"), ("assistant", "Porto it is."))}

    second_map: dict[str, str] = {}
    job = _import_chats(
        service, tmp_path, [parent, changed_fork], version=version, resolution=ConflictResolution.SKIP,
        conversation_id_map=second_map,
    )

    assert (job.successful_items, job.skipped_items) == (1, 1), job.warnings
    new_fork = service.db.get_conversation_by_id(second_map["archive-fork"])
    forked_from = service.db.message_store.get_messages_for_conversation(local_parent)[1]["id"]
    assert (new_fork["parent_conversation_id"], new_fork["root_id"], new_fork["forked_from_message_id"]) == (
        local_parent,
        local_parent,
        forked_from,
    )
    # Like a parent skipped by id, the skipped parent is not this import's write, so
    # other archive content that points at it is not linked to the local chat.
    assert "archive-parent" not in second_map


@pytest.mark.parametrize(
    "resolution, outcome",
    [
        (ConflictResolution.SKIP, "skipped"),
        (ConflictResolution.RENAME, f"imported as duplicate '{SHARED_TITLE} (1)'"),
    ],
)
def test_an_earlier_import_is_reported_with_the_local_chat_it_matched(service, tmp_path, resolution, outcome):
    """Like a divergent chat skipped by id, the job says what happened and to which local chat."""
    local_id = _add_local_chat(service.db, SHARED_TITLE, *TURNS)
    archive = _chat(SHARED_TITLE, "", chat_id="remote-chat-1", messages=_exported_messages(*TURNS))

    job = _import_one_chat(service, tmp_path, archive, version=ChatbookVersion.V1, resolution=resolution)

    assert job.warnings == [
        f"Earlier import detected for canonical conversation ID remote-chat-1 (local conversation {local_id}); {outcome}."
    ]


def test_reimported_twins_pair_with_the_copies_they_made(service, tmp_path):
    """Twin chats match their own earlier copies, not each other's.

    The fingerprint cannot tell twins apart, but their settings or character can
    differ, and a fork's lineage and the job's warnings follow the match. Within the
    window the oldest match wins, and an import writes chats in archive order.
    """
    twin_1 = {**_chat("Twin", "", chat_id="twin-1", messages=_exported_messages(*TURNS)), "settings": {"who": "first"}}
    twin_2 = {**_chat("Twin", "", chat_id="twin-2", messages=_exported_messages(*TURNS)), "settings": {"who": "second"}}
    fork = {
        **_chat("Fork", "", chat_id="fork", messages=_exported_messages(*TURNS, ("user", "More"))),
        "parent_conversation_id": "twin-1",
        "root_id": "twin-1",
        "forked_from_message_id": "archive-message-1",
    }
    first_map: dict[str, str] = {}
    _import_chats(
        service, tmp_path / "one", [twin_1], version=ChatbookVersion.V1_1, resolution=ConflictResolution.SKIP,
        conversation_id_map=first_map,
    )
    time.sleep(0.01)  # The second twin's copy is the newer one.
    second_map: dict[str, str] = {}
    _import_chats(
        service, tmp_path / "two", [twin_1, twin_2, fork], version=ChatbookVersion.V1_1,
        resolution=ConflictResolution.SKIP, conversation_id_map=second_map,
    )
    copy_1, copy_2 = first_map["twin-1"], second_map["twin-2"]
    changed_fork = {**fork, "messages": _exported_messages(*TURNS, ("user", "More"), ("assistant", "Sure."))}

    third_map: dict[str, str] = {}
    job = _import_chats(
        service, tmp_path / "three", [twin_1, twin_2, changed_fork], version=ChatbookVersion.V1_1,
        resolution=ConflictResolution.SKIP, conversation_id_map=third_map,
    )

    assert [warning for warning in job.warnings if warning.startswith("Earlier import")] == [
        f"Earlier import detected for canonical conversation ID twin-1 (local conversation {copy_1}); skipped.",
        f"Earlier import detected for canonical conversation ID twin-2 (local conversation {copy_2}); skipped.",
    ]
    assert service.db.get_conversation_by_id(third_map["fork"])["parent_conversation_id"] == copy_1


def test_a_fork_of_a_chat_skipped_by_id_keeps_the_message_it_was_forked_from(service, tmp_path):
    """The parent's archive ids are the local ids, so the fork links to that chat and message."""
    local_parent = _add_local_chat(service.db, "Trip", *TURNS)
    local_messages = service.db.message_store.get_messages_for_conversation(local_parent)
    parent = _chat(
        "Trip",
        "",
        chat_id=local_parent,
        messages=[
            {"id": message["id"], "role": message["sender"], "content": message["content"]}
            for message in local_messages
        ],
    )
    fork = {
        **_chat("Trip (fork)", "", chat_id="archive-fork", messages=_exported_messages(*TURNS, ("user", "Porto"))),
        "parent_conversation_id": local_parent,
        "root_id": local_parent,
        "forked_from_message_id": local_messages[1]["id"],
    }
    id_map: dict[str, str] = {}

    job = _import_chats(
        service, tmp_path, [parent, fork], version=ChatbookVersion.V1_1, resolution=ConflictResolution.SKIP,
        conversation_id_map=id_map,
    )

    assert (job.successful_items, job.skipped_items) == (1, 1), job.warnings
    new_fork = service.db.get_conversation_by_id(id_map["archive-fork"])
    assert (new_fork["parent_conversation_id"], new_fork["root_id"], new_fork["forked_from_message_id"]) == (
        local_parent,
        local_parent,
        local_messages[1]["id"],
    )


def test_a_fork_message_from_another_chat_is_not_linked(service, tmp_path):
    """The fork's message link is kept only when the message is in the parent chat it names."""
    local_parent = _add_local_chat(service.db, "Trip", *TURNS)
    elsewhere = _add_local_chat(service.db, "Elsewhere", *TURNS)
    other_message = service.db.message_store.get_messages_for_conversation(elsewhere)[0]["id"]
    fork = {
        **_chat("Trip (fork)", "", chat_id="archive-fork", messages=_exported_messages(*TURNS, ("user", "Porto"))),
        "parent_conversation_id": local_parent,
        "root_id": local_parent,
        "forked_from_message_id": other_message,
    }
    id_map: dict[str, str] = {}

    _import_chats(
        service, tmp_path, [fork], version=ChatbookVersion.V1_1, resolution=ConflictResolution.SKIP,
        conversation_id_map=id_map,
    )

    new_fork = service.db.get_conversation_by_id(id_map["archive-fork"])
    assert (new_fork["parent_conversation_id"], new_fork["forked_from_message_id"]) == (local_parent, None)


@pytest.mark.parametrize("resolution", [ConflictResolution.SKIP, ConflictResolution.RENAME])
def test_id_less_chats_with_the_same_title_in_one_archive_all_import(service, tmp_path, resolution):
    """A chat this import wrote is never the title conflict for a later chat without an id."""
    chats = [_chat(SHARED_TITLE, "First chat"), _chat(SHARED_TITLE, "Second chat")]

    job = _import_chats(service, tmp_path, chats, version=ChatbookVersion.V1, resolution=resolution)

    assert (job.successful_items, job.skipped_items) == (2, 0), job.warnings
    assert _local_titles(service) == [SHARED_TITLE, SHARED_TITLE]


@pytest.mark.parametrize(
    "resolution, expected_titles",
    [
        (ConflictResolution.SKIP, [SHARED_TITLE]),
        (ConflictResolution.RENAME, [SHARED_TITLE, f"{SHARED_TITLE} (1)", f"{SHARED_TITLE} (2)"]),
    ],
)
def test_id_less_chats_still_conflict_with_a_chat_that_was_already_local(
    service, tmp_path, resolution, expected_titles
):
    _add_local_chat(service.db, SHARED_TITLE, ("user", "Already here"))
    chats = [_chat(SHARED_TITLE, "First chat"), _chat(SHARED_TITLE, "Second chat")]

    job = _import_chats(service, tmp_path, chats, version=ChatbookVersion.V1, resolution=resolution)

    assert job.successful_items + job.skipped_items == 2, job.warnings
    assert _local_titles(service) == expected_titles
