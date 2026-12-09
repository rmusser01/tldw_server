"""Unit tests for C13 Full Graph Backup & Declared-Fidelity Import in ChatbookService (ADR-138)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Chat.retained_thinking import (
    PROVIDER_CONTINUATION_KEY,
    RETAINED_THINKING_KEY,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookContent,
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.unit


def _make_service(tmp_path: Path, name: str = "chacha.db") -> tuple[ChatbookService, CharactersRAGDB]:
    db = CharactersRAGDB(db_path=str(tmp_path / name), client_id="owner-1")
    svc = ChatbookService(user_id="1", db=db)
    return svc, db


def test_full_graph_export_and_import_preserves_neutral_chat_lineage_metadata_and_strips_continuation(
    tmp_path: Path,
) -> None:
    src_svc, src_db = _make_service(tmp_path, "src.db")
    # Neutral (characterless) root conversation + forked child
    root_id = src_db.add_conversation({"title": "Neutral Architecture Thread", "character_id": None})
    assert root_id
    m1 = src_db.add_message({"conversation_id": root_id, "sender": "user", "content": "Explain ADR-138"})
    m2 = src_db.add_message(
        {
            "conversation_id": root_id,
            "parent_message_id": m1,
            "sender": "assistant",
            "content": "Here is the breakdown.",
        }
    )
    assert m1 and m2
    src_db.add_message_metadata(
        m2,
        tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
        extra={
            RETAINED_THINKING_KEY: {
                "blocks": [{"type": "thinking", "text": "Check invariants"}],
                "provider": "anthropic",
                "signature_intact": True,
            },
            PROVIDER_CONTINUATION_KEY: {
                "provider": "anthropic",
                "response_id": "resp_never_export",
                "run_scoped": True,
            },
        },
    )
    src_db.upsert_conversation_settings(root_id, {"provider": "anthropic", "model": "claude-3-7-sonnet"})

    work_dir = tmp_path / "export_work"
    work_dir.mkdir()
    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="Backup", description="Full graph test")
    content = ChatbookContent()
    src_svc._collect_conversations([root_id], work_dir, manifest, content)

    exported = content.conversations[root_id]
    assert exported["neutral_chat"] is True
    assert exported["character_id"] is None
    assert exported["settings"]["provider"] == "anthropic"
    assert exported["fidelity_manifest"]["export_kind"] == "full_graph_backup_v1"
    assert "provider_continuation_v1" in exported["fidelity_manifest"]["stripped_domains"]
    assert exported["content_hash"]

    exported_m2 = next(m for m in exported["messages"] if m["id"] == m2)
    assert exported_m2["tool_calls"][0]["id"] == "call_1"
    assert RETAINED_THINKING_KEY in exported_m2["extra_metadata"]
    assert PROVIDER_CONTINUATION_KEY not in exported_m2["extra_metadata"]

    # Import into a fresh empty DB (no character cards at all!)
    dst_svc, dst_db = _make_service(tmp_path, "dst.db")
    import_job = ImportJob(
        job_id="imp-1",
        user_id="1",
        status=ImportStatus.IN_PROGRESS,
        chatbook_path=str(work_dir),
    )
    conv_id_map: dict[str, str] = {}
    msg_id_map: dict[tuple[str, str], str] = {}
    dst_svc._import_conversations(
        work_dir,
        manifest,
        [root_id],
        ConflictResolution.RENAME,
        False,
        import_job,
        conversation_id_map=conv_id_map,
        message_id_map=msg_id_map,
    )
    assert import_job.successful_items == 1
    assert import_job.failed_items == 0
    new_conv_id = conv_id_map[root_id]
    imported_conv = dst_db.get_conversation_by_id(new_conv_id)
    assert imported_conv is not None
    assert imported_conv["character_id"] is None
    restored_settings = dst_db.get_conversation_settings(new_conv_id)
    assert restored_settings is not None
    assert (restored_settings.get("settings") or restored_settings)["provider"] == "anthropic"

    new_m2 = msg_id_map[(root_id, m2)]
    meta = dst_db.get_message_metadata(new_m2)
    assert meta is not None
    assert meta["tool_calls"][0]["id"] == "call_1"
    assert RETAINED_THINKING_KEY in (meta.get("extra") or {})
    assert PROVIDER_CONTINUATION_KEY not in (meta.get("extra") or {})


def test_divergent_canonical_id_conflict_is_detected_and_not_silently_overwritten(tmp_path: Path) -> None:
    svc, db = _make_service(tmp_path, "conflict.db")
    conv_id = db.add_conversation({"title": "Original Local", "character_id": None})
    assert conv_id
    db.add_message({"conversation_id": conv_id, "sender": "user", "content": "Local version"})

    extract_dir = tmp_path / "extract"
    conv_dir = extract_dir / "content" / "conversations"
    conv_dir.mkdir(parents=True)
    divergent_payload = {
        "id": conv_id,
        "name": "Original Local",
        "character_id": None,
        "neutral_chat": True,
        "fidelity_manifest": {"export_kind": "full_graph_backup_v1", "lossy_fields": ["custom_widget"]},
        "messages": [{"id": "m-ext-1", "role": "user", "content": "Divergent remote edit"}],
    }
    (conv_dir / f"conversation_{conv_id}.json").write_text(json.dumps(divergent_payload), encoding="utf-8")

    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="Divergent", description="Test")
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import ContentItem
    manifest.content_items.append(
        ContentItem(
            id=conv_id,
            type=ContentType.CONVERSATION,
            title="Original Local",
            file_path=f"content/conversations/conversation_{conv_id}.json",
        )
    )

    # SKIP policy refuses silent overwrite and records explicit divergence + lossiness warnings
    skip_job = ImportJob(job_id="imp-skip", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    svc._import_conversations(extract_dir, manifest, [conv_id], ConflictResolution.SKIP, False, skip_job)
    assert skip_job.skipped_items == 1
    assert any("Divergent content" in w for w in skip_job.warnings)
    assert any("lossy fields" in w for w in skip_job.warnings)

    # RENAME policy imports divergent conversation as a separate copy instead of clobbering original
    rename_job = ImportJob(job_id="imp-rename", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    id_map: dict[str, str] = {}
    svc._import_conversations(
        extract_dir, manifest, [conv_id], ConflictResolution.RENAME, False, rename_job, conversation_id_map=id_map
    )
    assert rename_job.successful_items == 1
    assert id_map[conv_id] != conv_id


def test_child_first_fork_tree_import_preserves_root_and_parent_links(tmp_path: Path) -> None:
    svc, db = _make_service(tmp_path, "child_first.db")
    extract_dir = tmp_path / "extract_cf"
    conv_dir = extract_dir / "content" / "conversations"
    conv_dir.mkdir(parents=True)

    root_payload = {
        "id": "orig-root",
        "root_id": "orig-root",
        "name": "Tree Root",
        "character_id": None,
        "neutral_chat": True,
        "messages": [{"id": "m-root-1", "role": "user", "content": "Root prompt"}],
    }
    child_payload = {
        "id": "orig-child",
        "root_id": "orig-root",
        "parent_conversation_id": "orig-root",
        "forked_from_message_id": "m-root-1",
        "name": "Child Fork",
        "character_id": None,
        "neutral_chat": True,
        "messages": [{"id": "m-child-1", "role": "assistant", "content": "Child reply"}],
    }
    (conv_dir / "conversation_orig-root.json").write_text(json.dumps(root_payload), encoding="utf-8")
    (conv_dir / "conversation_orig-child.json").write_text(json.dumps(child_payload), encoding="utf-8")

    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="ChildFirst", description="Test")
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import ContentItem
    for cid, title in (("orig-child", "Child Fork"), ("orig-root", "Tree Root")):
        manifest.content_items.append(
            ContentItem(
                id=cid,
                type=ContentType.CONVERSATION,
                title=title,
                file_path=f"content/conversations/conversation_{cid}.json",
            )
        )

    job = ImportJob(job_id="imp-cf", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    conv_map: dict[str, str] = {}
    msg_map: dict[tuple[str, str], str] = {}
    # Pass child BEFORE root to prove two-pass lineage resolution restores root_id + parent + fork_msg!
    svc._import_conversations(
        extract_dir,
        manifest,
        ["orig-child", "orig-root"],
        ConflictResolution.RENAME,
        False,
        job,
        conversation_id_map=conv_map,
        message_id_map=msg_map,
    )
    assert job.successful_items == 2
    imported_root = db.get_conversation_by_id(conv_map["orig-root"])
    imported_child = db.get_conversation_by_id(conv_map["orig-child"])
    assert imported_root is not None and imported_child is not None
    assert imported_child["root_id"] == conv_map["orig-root"]
    assert imported_child["parent_conversation_id"] == conv_map["orig-root"]
    assert imported_child["forked_from_message_id"] == msg_map[("orig-root", "m-root-1")]


def test_overwrite_updates_in_place_lossy_policies_enforced_and_missing_character_fails(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import ContentItem

    svc, db = _make_service(tmp_path, "policies.db")
    conv_id = db.add_conversation({"title": "Canonical Thread", "character_id": None})
    assert conv_id
    db.add_message({"conversation_id": conv_id, "sender": "user", "content": "Old message"})

    extract_dir = tmp_path / "extract_pol"
    conv_dir = extract_dir / "content" / "conversations"
    conv_dir.mkdir(parents=True)

    # 1. OVERWRITE updates the existing canonical conversation IN-PLACE instead of duplicating
    overwrite_payload = {
        "id": conv_id,
        "name": "Canonical Thread Updated",
        "character_id": None,
        "neutral_chat": True,
        "messages": [{"id": "m-new-1", "role": "user", "content": "Replacement body"}],
    }
    (conv_dir / f"conversation_{conv_id}.json").write_text(json.dumps(overwrite_payload), encoding="utf-8")
    manifest = ChatbookManifest(version=ChatbookVersion.V1_1, name="OverwriteTest", description="Test")
    manifest.content_items.append(
        ContentItem(
            id=conv_id,
            type=ContentType.CONVERSATION,
            title="Canonical Thread Updated",
            file_path=f"content/conversations/conversation_{conv_id}.json",
        )
    )
    ow_job = ImportJob(job_id="imp-ow", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    ow_map: dict[str, str] = {}
    svc._import_conversations(
        extract_dir, manifest, [conv_id], ConflictResolution.OVERWRITE, False, ow_job, conversation_id_map=ow_map
    )
    assert ow_job.successful_items == 1
    assert ow_map[conv_id] == conv_id
    updated_conv = db.get_conversation_by_id(conv_id)
    assert updated_conv is not None and updated_conv["title"] == "Canonical Thread Updated"
    active_msgs = db.get_messages_for_conversation(conv_id)
    assert [m["content"] for m in active_msgs] == ["Replacement body"]

    # 2. ADR-138 Rule 4 lossy policies: warn_and_skip skips; reject_import fails
    lossy_id = "lossy-conv-1"
    lossy_payload = {
        "id": lossy_id,
        "name": "Lossy Thread",
        "character_id": None,
        "neutral_chat": True,
        "fidelity_manifest": {"export_kind": "full_graph_backup_v1", "lossy_fields": ["canvas_state"]},
        "messages": [{"id": "m-l-1", "role": "user", "content": "Hi"}],
    }
    (conv_dir / f"conversation_{lossy_id}.json").write_text(json.dumps(lossy_payload), encoding="utf-8")
    manifest.content_items.append(
        ContentItem(
            id=lossy_id,
            type=ContentType.CONVERSATION,
            title="Lossy Thread",
            file_path=f"content/conversations/conversation_{lossy_id}.json",
        )
    )
    skip_lossy_job = ImportJob(job_id="imp-ls", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    svc._import_conversations(
        extract_dir, manifest, [lossy_id], ConflictResolution.RENAME, False, skip_lossy_job, lossy_import_policy="warn_and_skip"
    )
    assert skip_lossy_job.skipped_items == 1
    assert skip_lossy_job.successful_items == 0

    reject_lossy_job = ImportJob(job_id="imp-lr", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    svc._import_conversations(
        extract_dir, manifest, [lossy_id], ConflictResolution.RENAME, False, reject_lossy_job, lossy_import_policy="reject_import"
    )
    assert reject_lossy_job.failed_items == 1
    assert reject_lossy_job.successful_items == 0

    # 3. Explicit missing non-None character_id with no default character fails cleanly (no silent neutral fallback)
    with db.transaction() as conn:
        conn.execute("UPDATE character_cards SET deleted = 1")
    missing_char_id = "missing-char-conv"
    missing_char_payload = {
        "id": missing_char_id,
        "name": "Missing Char Chat",
        "character_id": 999999,
        "messages": [{"id": "m-mc-1", "role": "user", "content": "Hello"}],
    }
    (conv_dir / f"conversation_{missing_char_id}.json").write_text(json.dumps(missing_char_payload), encoding="utf-8")
    manifest.content_items.append(
        ContentItem(
            id=missing_char_id,
            type=ContentType.CONVERSATION,
            title="Missing Char Chat",
            file_path=f"content/conversations/conversation_{missing_char_id}.json",
        )
    )
    v1_manifest = ChatbookManifest(version=ChatbookVersion.V1, name="V1MissingChar", description="Test")
    v1_manifest.content_items = list(manifest.content_items)
    mc_job = ImportJob(job_id="imp-mc", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path=str(extract_dir))
    svc._import_conversations(
        extract_dir, v1_manifest, [missing_char_id], ConflictResolution.RENAME, False, mc_job
    )
    assert mc_job.failed_items == 1
    assert mc_job.successful_items == 0
