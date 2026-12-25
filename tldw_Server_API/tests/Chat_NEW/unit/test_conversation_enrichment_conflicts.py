"""Exercise the write boundaries of conversation tagging and batched clustering."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat import conversation_enrichment as enrichment
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


def _conversation(db: CharactersRAGDB, **fields: str) -> str:
    return db.add_conversation({"title": "Invoices", "assistant_kind": "persona", "assistant_id": "p", **fields})


def _edit(db: CharactersRAGDB, cid: str, **fields: str) -> None:
    version = db.get_conversation_by_id(cid)["version"]
    assert db.update_conversation(cid, fields, version)  # nosec B101


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def enrichment_db(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[CharactersRAGDB]:
    """Use the same per-test database backends as the enrichment lifecycle tests."""
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "cluster.db", client_id="3", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.mark.parametrize("edit_attempt", [1, 2], ids=["initial", "retry"])
@pytest.mark.parametrize("force", [False, True])
def test_manual_edit_during_scoring(
    enrichment_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, edit_attempt: int, force: bool
) -> None:
    """Commit the edit after scoring but before the versioned keyword replacement."""
    db = enrichment_db
    cid = _conversation(db)
    db.link_conversation_to_keyword(cid, db.add_keyword("curated"))
    for _ in range(3):
        db.add_message({"conversation_id": cid, "sender": "user", "content": "billing"})
    latest = db.message_store.get_recent_tagging_messages(cid, 1)[0]["id"]
    extract = enrichment._extract_keywords
    attempts = 0

    def score(texts: list[str], limit: int) -> list[str]:
        nonlocal attempts
        words = extract(texts, limit)
        attempts += 1
        if attempts < edit_attempt:
            _edit(db, cid, title="Revised")
        elif attempts == edit_attempt:
            _edit(db, cid, topic_label="My label", topic_label_source="manual")
        return words

    monkeypatch.setattr(enrichment, "_extract_keywords", score)
    result = enrichment.auto_tag_conversation(
        db, cid, owner_user_id=db.client_id, force=force, trigger_clustering=False
    )
    row = db.get_conversation_by_id(cid)
    assert attempts == edit_attempt + int(force)  # nosec B101
    assert result.reason == ("updated" if force else "manual_override")  # nosec B101
    assert row["topic_label_source"] == ("auto" if force else "manual")  # nosec B101
    assert row["topic_label"] == (row["title"] if force else "My label")  # nosec B101
    assert row["topic_last_tagged_message_id"] == latest  # nosec B101
    assert [k["keyword"] for k in db.get_keywords_for_conversation(cid)] == [  # nosec B101
        "billing" if force else "curated"
    ]


def test_repeated_conflicts_leave_the_original_watermark_retryable(
    enrichment_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = enrichment_db
    cid = _conversation(db)
    for _ in range(3):
        db.add_message({"conversation_id": cid, "sender": "user", "content": "billing"})
    before = db.get_conversation_by_id(cid)
    extract = enrichment._extract_keywords

    def conflict(texts: list[str], limit: int) -> list[str]:
        _edit(db, cid, title=f"Edited {db.get_conversation_by_id(cid)['version']}")
        return extract(texts, limit)

    with monkeypatch.context() as scoped:
        scoped.setattr(enrichment, "_extract_keywords", conflict)
        result = enrichment.auto_tag_conversation(db, cid, owner_user_id=db.client_id, trigger_clustering=False)
    assert result.reason == "update_failed"  # nosec B101
    row = db.get_conversation_by_id(cid)
    assert row["version"] == before["version"] + 3  # nosec B101
    for field in ("topic_label", "topic_last_tagged_message_id", "topic_last_tagged_at"):
        assert row[field] == before[field]  # nosec B101
    assert db.get_keywords_for_conversation(cid) == []  # nosec B101
    retry = enrichment.auto_tag_conversation(db, cid, owner_user_id=db.client_id, trigger_clustering=False)
    assert retry.updated and retry.topic_label == row["title"]  # nosec B101


@pytest.mark.parametrize("allow_opt_out", [True, False])
def test_intervening_opt_out_controls_assignment_and_membership(
    enrichment_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch, allow_opt_out: bool
) -> None:
    """Commit late opt-outs after discovery, including a cluster losing its only member."""
    db = enrichment_db
    staying = _conversation(db, topic_label="Billing")
    leaving = _conversation(db, topic_label="Billing")
    # Normal discovery excludes a row already assigned to the expected cluster.
    already = _conversation(db, topic_label="Billing", cluster_id=enrichment._cluster_id_for_label("Billing"))
    only = _conversation(db, topic_label="Receipts")
    existing = enrichment._cluster_id_for_label("Shipping")
    last = _conversation(db, topic_label="Shipping", cluster_id=existing)
    db.upsert_conversation_cluster(existing, title="Shipping", size=1)
    search = db.search_conversations

    def discover(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows = search(*args, **kwargs)
        monkeypatch.setattr(db, "search_conversations", search)
        for cid in (leaving, already, only, last):
            _edit(db, cid, cluster_id=enrichment.CLUSTER_ID_OPT_OUT)
        return rows

    monkeypatch.setattr(db, "search_conversations", discover)
    result = enrichment.cluster_conversations_for_user(db, allow_opt_out=allow_opt_out)
    billing = db.get_conversation_by_id(staying)["cluster_id"]
    receipts = enrichment._cluster_id_for_label("Receipts")
    for cid, expected in ((leaving, billing), (already, billing), (only, receipts), (last, existing)):
        assert db.get_conversation_by_id(cid)["cluster_id"] == (  # nosec B101
            enrichment.CLUSTER_ID_OPT_OUT if allow_opt_out else expected
        )
    assert result.updated_conversations == (1 if allow_opt_out else 5)  # nosec B101
    assert result.skipped_opt_out == (4 if allow_opt_out else 0)  # nosec B101
    assert db.get_conversation_cluster(existing)["size"] == (0 if allow_opt_out else 1)  # nosec B101
    assert result.clusters_written == (2 if allow_opt_out else 3)  # nosec B101
    assert db.get_conversation_cluster(billing)["size"] == (1 if allow_opt_out else 3)  # nosec B101
    assert (db.get_conversation_cluster(receipts) is None) == allow_opt_out  # nosec B101

    before = db.get_conversation_by_id(staying)["version"]
    again = enrichment.cluster_conversations_for_user(db, allow_opt_out=allow_opt_out)
    assert again.updated_conversations == 0  # nosec B101
    assert db.get_conversation_by_id(staying)["version"] == before  # nosec B101


def test_membership_query_counts_only_live_global_conversations_for_the_client(enrichment_db: CharactersRAGDB) -> None:
    db = enrichment_db
    _conversation(db, cluster_id="shared")
    _conversation(db, cluster_id="shared", client_id="other")
    _conversation(db, cluster_id="elsewhere", client_id="other")
    deleted = _conversation(db, cluster_id="shared")
    db.soft_delete_conversation(deleted, db.get_conversation_by_id(deleted)["version"])
    db.workspace_store.upsert_workspace("test-space", "Workspace")
    _conversation(db, cluster_id="shared", scope_type="workspace", workspace_id="test-space")
    db.upsert_conversation_cluster("empty", title="Empty", size=1)
    db.upsert_conversation_cluster("other_empty", title="Other Empty", size=1, client_id="other")

    assert db.conversation_store.global_cluster_sizes() == {"shared": 1, "empty": 0}  # nosec B101
    assert db.conversation_store.global_cluster_sizes(client_id="other") == {  # nosec B101
        "shared": 1,
        "other_empty": 0,
        "elsewhere": 1,
    }


@pytest.mark.parametrize("opt_out", [True, False])
def test_last_member_leaves_before_next_discovery(enrichment_db: CharactersRAGDB, opt_out: bool) -> None:
    """An earlier opt-out or topic change must also retire a previously populated cluster."""
    db = enrichment_db
    cid = _conversation(db, topic_label="Shipping")
    enrichment.cluster_conversations_for_user(db)
    previous = enrichment._cluster_id_for_label("Shipping")
    db.upsert_conversation_cluster(previous, title="Custom title", centroid="kept", size=1)
    other = enrichment._cluster_id_for_label("Other")
    _conversation(db, cluster_id=other, client_id="other")
    db.upsert_conversation_cluster(other, title="Other", size=1, client_id="other")
    if opt_out:
        _edit(db, cid, cluster_id=enrichment.CLUSTER_ID_OPT_OUT)
    else:
        _edit(db, cid, topic_label="Billing")
    enrichment.cluster_conversations_for_user(db)
    cluster = db.get_conversation_cluster(previous)
    assert cluster["size"] == 0
    assert cluster["title"] == "Custom title"
    assert cluster["centroid"] == "kept"
    assert db.get_conversation_cluster(other, client_id="other")["size"] == 1
    assert enrichment.cluster_conversations_for_user(db).clusters_written == int(not opt_out)


def test_cluster_metadata_isolation_and_concurrent_topic_preservation(
    enrichment_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clustering isolates shared cluster IDs per client, preserves custom metadata and concurrent topic edits, and ignores workspace conversations (#5189)."""
    db = enrichment_db
    # Tenant isolation on identical cluster_id ("topic-billing-..." and "unclustered")
    c_main = _conversation(db, topic_label="Billing")
    _conversation(db, topic_label="Billing", client_id="other")
    _conversation(db, topic_label="Billing", client_id="other")
    enrichment.cluster_conversations_for_user(db)
    enrichment.cluster_conversations_for_user(db, client_id="other")
    billing = enrichment._cluster_id_for_label("Billing")
    assert db.get_conversation_cluster(billing)["size"] == 1
    assert db.get_conversation_cluster(billing, client_id="other")["size"] == 2

    # Custom title & centroid preserved across live cluster reruns
    db.upsert_conversation_cluster(billing, title="Custom Billing", centroid="vec-1", size=1)
    enrichment.cluster_conversations_for_user(db)
    refreshed = db.get_conversation_cluster(billing)
    assert refreshed["title"] == "Custom Billing"
    assert refreshed["centroid"] == "vec-1"
    assert refreshed["size"] == 1

    # Workspace conversation sharing the same cluster_id must not block retiring empty global cluster
    db.workspace_store.upsert_workspace("ws-cluster-scope", "WS")
    _conversation(db, cluster_id=billing, scope_type="workspace", workspace_id="ws-cluster-scope")
    _edit(db, c_main, cluster_id=enrichment.CLUSTER_ID_OPT_OUT)
    enrichment.cluster_conversations_for_user(db)
    assert db.get_conversation_cluster(billing)["size"] == 0
    # Other client's identical cluster_id must remain untouched
    assert db.get_conversation_cluster(billing, client_id="other")["size"] == 2

    # Concurrent topic_label change between discovery and batched UPDATE must not be overwritten
    c_race = _conversation(db, topic_label="Support")
    search = db.search_conversations

    def _discover_with_topic_edit(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        rows = search(*args, **kwargs)
        monkeypatch.setattr(db, "search_conversations", search)
        _edit(db, c_race, topic_label="Legal", topic_label_source="manual")
        return rows

    monkeypatch.setattr(db, "search_conversations", _discover_with_topic_edit)
    enrichment.cluster_conversations_for_user(db)
    # Must NOT have been assigned to stale "Support" cluster
    assert db.get_conversation_by_id(c_race)["cluster_id"] != enrichment._cluster_id_for_label("Support")
