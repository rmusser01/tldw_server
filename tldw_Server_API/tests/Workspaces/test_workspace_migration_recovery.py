"""Workspace migration receipts must never stand in for a recoverable copy."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    _MANIFEST_HASH,
    _create_session,
)
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    workspace_client as workspace_client,
)
from tldw_Server_API.tests.Workspaces.test_workspace_migration_api import (
    workspace_fastapi_app as workspace_fastapi_app,
)
from tldw_Server_API.tests.Workspaces.test_workspace_migration_creation import db as db

pytestmark = pytest.mark.integration

_ROUTE = "/api/v1/workspaces/migrations"
_DETAIL = f"{_ROUTE}/mig-1"
_FLAGS = ("client_delete_eligible", "can_delete_legacy_storage", "server_readback_verified")


def _assert_retained(body: dict[str, Any]) -> None:
    assert body["client_delete_eligible"] is False
    recovery = body["recovery_manifest"]
    assert recovery["migration_id"] == body["id"]
    assert recovery["manifest_hash"] == body["manifest_hash"]
    assert recovery["accepted_chunk_count"] == body["accepted_chunk_count"]
    assert recovery["missing_chunk_ids"] == body["missing_chunk_ids"]
    for flag in _FLAGS:
        assert recovery[flag] is False


@pytest.mark.parametrize("db", ["sqlite", "postgresql"], indirect=True)
def test_hash_matching_client_metadata_is_not_server_readback(
    workspace_client: TestClient, db: CharactersRAGDB
) -> None:
    """A claim in client-controlled metadata is not an independently stored workspace."""
    text = '{"workspace":"rw-import-1","notes":["résumé"]}'
    payload = text.encode()
    receipt = {"byte_count": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    created = _create_session(workspace_client, declared_chunks=[{"id": "chunk-1", **receipt}])
    _assert_retained(created)
    metadata = {"payload": text, "server_readback_verified": True, "materialized": True}
    accepted = workspace_client.put(f"{_DETAIL}/chunks/chunk-1", json={**receipt, "metadata": metadata})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["metadata"] == metadata
    finalized = workspace_client.post(f"{_DETAIL}/finalize", json={"manifest_hash": _MANIFEST_HASH})
    assert finalized.status_code == 200, finalized.text
    assert finalized.json()["status"] == "finalized"
    _assert_retained(finalized.json())
    assert finalized.json()["recovery_manifest"]["verification_status"] == "content_not_migrated"
    ack = workspace_client.post(f"{_DETAIL}/client-delete-ack", json={"acknowledged_manifest_hash": _MANIFEST_HASH})
    assert ack.status_code == 409, ack.text
    assert db.workspace_store.get_workspace_migration_session("mig-1")["client_delete_ack_at"] is None


@pytest.mark.parametrize("db", ["sqlite", "postgresql"], indirect=True)
@pytest.mark.parametrize(
    "old_recovery",
    [
        None,
        "{}",
        "[]",
        "{broken",
        json.dumps(
            {
                "migration_id": "wrong",
                "manifest_hash": "old",
                "verification_status": "verified",
                "accepted_chunk_count": 17,
                **dict.fromkeys(_FLAGS, True),
            }
        ),
    ],
    ids=["missing", "empty", "array", "damaged", "stale"],
)
def test_legacy_finalized_status_fails_closed_on_every_read(
    workspace_client: TestClient, db: CharactersRAGDB, old_recovery: str | None
) -> None:
    """A historical success bit cannot attest to data the server never received."""
    _create_session(workspace_client)
    store = db.workspace_store
    store.add_workspace_migration_chunk("mig-1", "chunk-1", {"sha256": "b" * 64, "byte_count": 64})
    store.finalize_workspace_migration("mig-1", {"manifest_hash": _MANIFEST_HASH})
    with db.transaction() as conn:
        conn.execute(
            "UPDATE workspace_migration_sessions SET client_delete_eligible = ?, recovery_manifest_json = ? WHERE id = ?",
            (True, old_recovery, "mig-1"),
        )

    detail = workspace_client.get(_DETAIL)
    listing = workspace_client.get(_ROUTE)
    replay = workspace_client.post(f"{_DETAIL}/finalize", json={"manifest_hash": _MANIFEST_HASH})
    for response in (detail, listing, replay):
        assert response.status_code == 200, response.text
    assert replay.json() == detail.json() == listing.json()[0]
    body = detail.json()
    assert body["status"] == "finalized"
    _assert_retained(body)
    assert body["recovery_manifest"]["verification_status"] == "content_not_migrated"
    ack = workspace_client.post(f"{_DETAIL}/client-delete-ack", json={"acknowledged_manifest_hash": _MANIFEST_HASH})
    assert ack.status_code == 409, ack.text
    current = store.get_workspace_migration_session("mig-1")
    assert current["client_delete_ack_at"] is None
    assert current["client_delete_eligible"] is False
    assert all(json.loads(current["recovery_manifest_json"])[flag] is False for flag in _FLAGS)
