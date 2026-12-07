"""The payload selected by a v1.1 manifest must be the one persisted on import."""

import hashlib
import json
import zipfile

import pytest

from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Chatbooks.test_chatbooks_linked_content_roundtrip import (
    NOTE,
)
from tldw_Server_API.tests.Chatbooks.test_chatbooks_linked_content_roundtrip import (
    linked_archive as linked_archive,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("layout", ["declared-only", "both", "legacy-null"])
async def test_public_import_persists_verified_members(linked_archive, layout):
    _, destination, service, exported, _, _, _ = linked_archive
    with zipfile.ZipFile(exported) as source:
        members = {entry.filename: source.read(entry) for entry in source.infolist()}
    manifest = json.loads(members["manifest.json"])
    inventory = {row["path"]: row for row in manifest["file_inventory"]}
    for item in manifest["content_items"]:
        conventional = item["file_path"]
        if layout == "legacy-null":
            item["file_path"] = None
            continue

        declared = "collection/" + conventional
        item["file_path"] = declared
        members[declared] = members.pop(conventional)
        row = inventory[conventional]
        row["path"] = declared
        if layout == "both":
            other = members[declared].replace(b"Rowan", b"Cedar").replace(b"Selene", b"Dawn")
            assert other != members[declared]  # nosec B101
            members[conventional] = other
            manifest["file_inventory"].append(
                {
                    **row,
                    "path": conventional,
                    "size_bytes": len(other),
                    "content_item_ids": [],
                    "integrity": {**row["integrity"], "value": "sha256:" + hashlib.sha256(other).hexdigest()},
                }
            )

    members["manifest.json"] = json.dumps(manifest).encode()
    archive = service.import_dir / "collection.chatbook"
    with zipfile.ZipFile(archive, "w") as output:
        for name, body in members.items():
            output.writestr(name, body)

    okay, message, result = await service.import_chatbook(
        str(archive),
        content_selections=None,
        conflict_resolution=ConflictResolution.SKIP,
        prefix_imported=False,
        async_mode=False,
    )
    assert okay, message  # nosec B101
    assert (result["successful_items"], result["failed_items"]) == (4, 0)  # nosec B101

    destination.close_all_connections()
    reopened = CharactersRAGDB(destination.db_path, client_id="2")
    try:
        character = reopened.get_character_card_by_name("Rowan Archivist")
        (conversation,) = reopened.search_conversations_by_title("Rowan conversation")
        assert conversation["character_id"] == character["id"]  # nosec B101
        messages = reopened.get_messages_for_conversation(conversation["id"])
        assert [row["content"] for row in messages] == ["Telescope?", "Selene"]  # nosec B101
        (note,) = reopened.list_notes()
        assert (note["title"], note["content"]) == ("Rowan Note", NOTE)  # nosec B101
        documents = DocumentGeneratorService(reopened, "2")
        (document,) = documents.list_documents(conversation_id=conversation["id"])
        assert (document["title"], documents.get_document(document["id"])["content"]) == (  # nosec B101
            "Rowan briefing",
            "Selene",
        )
    finally:
        reopened.close_all_connections()
