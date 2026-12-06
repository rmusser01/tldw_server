from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Moderation.review_store import ModerationReviewStore


def _item_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "idempotency_key": "chat:42:input:user-7:pii:block:abc123",
        "phase": "input",
        "source_type": "chat",
        "source_id": "42",
        "user_id": "user-7",
        "session_id": "session-9",
        "severity": "high",
        "category": "pii",
        "safe_fields": {"excerpt": True, "context": True},
        "excerpt": "before [REDACTED] after",
        "context": {"conversation_id": "42"},
        "effective_policy": {"enabled": True, "input_action": "block"},
        "matches": [
            {
                "rule_id": "rule-1",
                "pattern_type": "regex",
                "category": "pii",
                "action": "block",
                "sample": "before [REDACTED] after",
                "confidence": 0.86,
            }
        ],
        "recommended_action": "block",
    }
    payload.update(overrides)
    return payload


@pytest.mark.unit
def test_review_store_creates_schema_and_idempotent_items(tmp_path):
    db_path = tmp_path / "moderation_review.db"
    store = ModerationReviewStore(db_path)

    first = store.upsert_item(_item_payload())
    second = store.upsert_item(_item_payload())

    assert first["id"] == second["id"]
    assert second["excerpt"] == "before [REDACTED] after"

    with sqlite3.connect(db_path) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
    assert {
        "moderation_review_items",
        "moderation_review_decisions",
        "moderation_review_audit_events",
    }.issubset(tables)


@pytest.mark.unit
@pytest.mark.parametrize("openers", [1, 4], ids=["single", "concurrent"])
def test_populated_legacy_decisions_keep_history_and_support_new_undo(tmp_path, openers):
    db_path = tmp_path / "moderation_review.db"
    store = ModerationReviewStore(db_path)
    item_id = store.upsert_item(_item_payload())["id"]
    original = store.record_decision(item_id, action="approve", decided_by="reviewer", reason="original reason")
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX idx_moderation_review_decisions_undo_hash")
        conn.execute("ALTER TABLE moderation_review_decisions DROP COLUMN undo_token_hash")
        conn.execute("ALTER TABLE moderation_review_decisions DROP COLUMN undo_expires_at")

    ready = Barrier(openers)

    def open_store(_):
        ready.wait(timeout=10)
        return ModerationReviewStore(db_path)

    with ThreadPoolExecutor(max_workers=openers) as threads:
        stores = list(threads.map(open_store, range(openers)))
    upgraded = stores[0]
    historical, = upgraded.get_item(item_id, include_history=True)["decision_history"]
    assert (historical["id"], historical["reason"], historical["undo_eligible"]) == (
        original["id"], "original reason", False,
    )
    new = upgraded.record_decision(item_id, action="block", decided_by="reviewer")
    assert upgraded.undo_decision(item_id, undo_token=new["undo_token"], actor_id="reviewer")["status"] == "approved"

    for _ in range(2):
        reopened = ModerationReviewStore(db_path)
        history = reopened.get_item(item_id, include_history=True)["decision_history"]
        assert {row["id"] for row in history} == {original["id"], new["id"]}
        assert reopened.list_audit(item_id=item_id, limit=10)["events"][0]["action"] == "decision.undo"
    with sqlite3.connect(db_path) as conn:
        indexes = conn.execute("PRAGMA index_list(moderation_review_decisions)").fetchall()
        undo_indexes = [index for index in indexes if index[1] == "idx_moderation_review_decisions_undo_hash"]
        assert [(index[2], index[4]) for index in undo_indexes] == [(1, 1)]  # unique and partial


@pytest.mark.unit
def test_review_store_filters_paginates_decides_undoes_and_audits(tmp_path):
    store = ModerationReviewStore(tmp_path / "moderation_review.db")
    item_a = store.upsert_item(
        _item_payload(
            idempotency_key="a",
            category="pii",
            severity="high",
            created_at="2026-05-12T20:00:00Z",
        )
    )
    item_b = store.upsert_item(
        _item_payload(
            idempotency_key="b",
            category="toxicity",
            severity="medium",
            created_at="2026-05-12T20:01:00Z",
        )
    )

    page_1 = store.list_items(filters={"status": "needs_review"}, limit=1)
    assert [item["id"] for item in page_1["items"]] == [item_b["id"]]
    assert page_1["next_cursor"] is not None

    page_2 = store.list_items(filters={"status": "needs_review"}, limit=1, cursor=page_1["next_cursor"])
    assert [item["id"] for item in page_2["items"]] == [item_a["id"]]
    assert page_2["next_cursor"] is None

    oldest_first = store.list_items(filters={"status": "needs_review", "sort": "oldest"}, limit=2)
    assert [item["id"] for item in oldest_first["items"]] == [item_a["id"], item_b["id"]]

    filtered = store.list_items(filters={"category": "pii"}, limit=10)
    assert [item["id"] for item in filtered["items"]] == [item_a["id"]]

    decision = store.record_decision(
        item_a["id"],
        action="approve",
        decided_by="principal:user-7",
        reason="Looks safe after review",
    )
    assert decision["status"] == "approved"
    assert decision["previous_status"] == "needs_review"
    assert decision["undo_token"]
    assert store.get_item(item_a["id"])["status"] == "approved"

    undone = store.undo_decision(
        item_a["id"],
        undo_token=decision["undo_token"],
        actor_id="principal:user-7",
    )
    assert undone["status"] == "needs_review"

    audit = store.list_audit(limit=10)
    assert [event["action"] for event in audit["events"]] == [
        "decision.undo",
        "decision.approve",
        "item.created",
        "item.created",
    ]


@pytest.mark.unit
def test_review_store_redacts_content_but_keeps_audit_and_metadata(tmp_path):
    store = ModerationReviewStore(tmp_path / "moderation_review.db")
    item = store.upsert_item(_item_payload())

    redacted = store.redact_item_content(item["id"], actor_id="privacy-officer")

    assert redacted["excerpt"] == "[content redacted]"
    assert redacted["context"] == {
        "redacted": True,
        "message": "Context removed from moderation review item",
    }
    assert redacted["matches"][0]["sample"] == "[content redacted]"
    assert redacted["content_redacted_at"] is not None
    assert redacted["safe_fields"]["excerpt"] is False

    audit = store.list_audit(item_id=item["id"], limit=10)
    assert audit["events"][0]["action"] == "content.redacted"


@pytest.mark.unit
def test_neutral_incident_single_bulk_decision_undo_audit_and_refresh_share_id(tmp_path):
    from tldw_Server_API.app.core.Moderation.review_service import ModerationReviewService

    store = ModerationReviewStore(tmp_path / "review.db")
    service = ModerationReviewService(store)
    item = store.upsert_item(
        _item_payload(
            phase="unspecified",
            source_type="moderation_engine",
            category="moderation_engine_failure",
            matches=[],
            effective_policy={},
            recommended_action="escalate",
        )
    )
    identity = item["id"]
    single = service.record_decision(identity, action="escalate", actor_id="ops", reason="investigate")
    assert single["item"]["id"] == identity
    service.undo_decision(identity, undo_token=single["undo_token"], actor_id="ops")
    bulk = service.bulk_decision(item_ids=[identity], action="dismiss", actor_id="ops")
    assert bulk["ok_count"] == 1
    assert bulk["results"][0]["item"]["id"] == identity
    service.undo_decision(identity, undo_token=bulk["results"][0]["undo_token"], actor_id="ops")
    assert service.list_items()["items"][0]["id"] == identity
    assert len(service.get_item(identity)["decision_history"]) == 2
    assert {event["item_id"] for event in service.list_audit()["events"]} == {identity}
