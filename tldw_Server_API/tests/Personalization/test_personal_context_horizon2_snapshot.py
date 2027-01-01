from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from tldw_profile_core import (
    ActorType,
    ProfileControls,
    ProfileProposal,
    ProfileProvenance,
    ProfileRecord,
    ProposalOperation,
    ProvenanceSource,
    RecordKind,
    RecordState,
)

from tldw_Server_API.app.api.v1.API_Deps.personal_context_deps import (
    get_personal_context_service,
)
from tldw_Server_API.app.api.v1.endpoints.personal_context import router
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.Personalization.personal_context_repository import (
    PersonalContextRepository,
)
from tldw_Server_API.app.core.Personalization.personal_context_service import (
    PersonalContextService,
)
from tldw_Server_API.tests.Personalization.personal_context_test_support import (
    encoded_master_key,
)

pytestmark = pytest.mark.unit


def _ids():
    counters: defaultdict[str, int] = defaultdict(int)

    def issue(label: str) -> str:
        counters[label] += 1
        return f"{label}-{counters[label]}"

    return issue


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("TLDW_PERSONAL_CONTEXT_MASTER_KEY", encoded_master_key())
    fixed_now = datetime.now(UTC).replace(microsecond=0)
    service = PersonalContextService(
        PersonalContextRepository(PersonalizationDB(str(tmp_path / "personalization.db"))),
        clock=lambda: fixed_now,
        id_factory=_ids(),
        workspace_access=lambda workspace_id: workspace_id == "workspace-owned",
    )
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/personal-context")
    app.dependency_overrides[get_personal_context_service] = lambda: service
    with TestClient(app) as client:
        yield client, service, fixed_now


def _record_body(
    scope_id: str,
    *,
    subject: str,
    value: str,
    visibility: str = "agent_visible",
) -> dict:
    return {
        "scope_id": scope_id,
        "payload": {
            "schema_version": 1,
            "kind": "preference",
            "subject": subject,
            "polarity": "like",
            "value": value,
        },
        "semantic_key": {
            "namespace": "preference",
            "subject": subject,
        },
        "controls": {
            "sync_mode": "syncable",
            "agent_visibility": visibility,
        },
    }


def test_snapshot_returns_only_agent_visible_records_with_excluded_counts(api) -> None:
    client, _service, _now = api
    created = client.post("/api/v1/personal-context/manifest", json={"runtime_enabled": True})
    assert created.status_code == 201
    scope_id = client.get("/api/v1/personal-context/scopes").json()["items"][0]["scope_id"]

    # Create one agent-visible record and one user-only record
    r1 = client.post(
        "/api/v1/personal-context/records",
        json=_record_body(scope_id, subject="response.style", value="concise", visibility="agent_visible"),
    )
    assert r1.status_code == 201
    r2 = client.post(
        "/api/v1/personal-context/records",
        json=_record_body(scope_id, subject="private.note", value="secret-only", visibility="user_only"),
    )
    assert r2.status_code == 201

    resp = client.get("/api/v1/personal-context/snapshot")
    assert resp.status_code == 200
    body = resp.json()
    assert body["runtime_enabled"] is True
    assert body["snapshot_version"]
    assert len(body["items"]) == 1
    assert body["items"][0]["payload"]["value"] == "concise"
    assert body["excluded_counts"]["user_only"] == 1


def test_review_proposal_supports_inline_edited_payload_on_accept_and_forbids_on_reject(api) -> None:
    client, service, now = api
    client.post("/api/v1/personal-context/manifest", json={"runtime_enabled": True})
    manifest = client.get("/api/v1/personal-context/manifest").json()
    scope_id = client.get("/api/v1/personal-context/scopes").json()["items"][0]["scope_id"]

    proposed_record = ProfileRecord.model_validate(
        {
            "schema_version": 1,
            "record_id": "rec-prop-1",
            "profile_id": manifest["profile_id"],
            "scope_id": scope_id,
            "kind": RecordKind.PREFERENCE,
            "payload": {
                "schema_version": 1,
                "kind": "preference",
                "subject": "code.language",
                "polarity": "like",
                "value": "python",
            },
            "semantic_key": {"namespace": "preference", "subject": "code.language"},
            "state": RecordState.ACTIVE,
            "controls": ProfileControls(sync_mode="syncable", agent_visibility="agent_visible"),
            "provenance": ProfileProvenance(
                source=ProvenanceSource.AGENT,
                actor=ActorType.AGENT,
                reason_code="observed_in_chat",
            ),
            "version_id": "rec-ver-1",
            "parent_version_id": None,
            "created_at": now,
            "updated_at": now,
            "expires_at": None,
            "no_expiry": False,
        }
    )
    proposal = ProfileProposal(
        schema_version=1,
        proposal_id="prop-edit-1",
        profile_id=manifest["profile_id"],
        scope_id=scope_id,
        operation=ProposalOperation.CREATE,
        target_record_id=None,
        base_version_id=None,
        proposed_record=proposed_record,
        confidence=0.9,
        provenance=ProfileProvenance(
            source=ProvenanceSource.AGENT,
            actor=ActorType.AGENT,
            reason_code="observed_in_chat",
        ),
        created_at=now,
        expires_at=now + timedelta(days=90),
    )
    service.create_proposal(proposal)

    edited_payload = {
        "schema_version": 1,
        "kind": "preference",
        "subject": "code.language",
        "polarity": "like",
        "value": "python and typescript",
    }
    # Reject + edited payload must fail validation (422)
    bad_reject = client.post(
        "/api/v1/personal-context/proposals/prop-edit-1/review",
        json={"action": "reject", "payload": edited_payload},
    )
    assert bad_reject.status_code == 422

    # Accept with edited payload saves the edited value atomically
    accepted = client.post(
        "/api/v1/personal-context/proposals/prop-edit-1/review",
        json={"action": "accept", "payload": edited_payload},
    )
    assert accepted.status_code == 200
    data = accepted.json()
    assert data["record"]["payload"]["value"] == "python and typescript"
    assert data["receipt"]["state"] == "accepted"


def test_workspace_instructions_reads_bounded_files_and_rejects_escaped_symlinks(tmp_path) -> None:
    from tldw_Server_API.app.api.v1.endpoints.workspaces import _collect_workspace_instructions

    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("TOP SECRET", encoding="utf-8")
    (root / "AGENTS.md").write_text("Follow repo guidelines.", encoding="utf-8")
    (root / "CLAUDE.md").symlink_to(outside)

    result = _collect_workspace_instructions(
        "ws-1",
        [{"id": "root-1", "kind": "host_local", "host_path": str(root), "is_primary": True}],
    )
    assert result["authority"] == "workspace_primary_root"
    assert [item["filename"] for item in result["items"]] == ["AGENTS.md"]
    assert result["items"][0]["excerpt"] == "Follow repo guidelines."
    assert len(result["items"][0]["sha256"]) == 64
