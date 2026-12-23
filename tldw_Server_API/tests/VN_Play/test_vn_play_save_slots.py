from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints.vn_play import _service as vn_play_service_dependency
from tldw_Server_API.app.api.v1.endpoints.vn_play import router as vn_play_router
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.VN_Play.constants import TURN_STATUS_PENDING
from tldw_Server_API.app.core.VN_Play.service import (
    DeterministicVNPlayTurnAdapter,
    VNPlayConflictError,
    VNPlayNotFoundError,
    VNPlayService,
)


@pytest.fixture
def chacha_db(tmp_path) -> Generator[CharactersRAGDB, None, None]:
    database = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="vn-play-save-slot-test")
    yield database
    database.close_connection()


@pytest.fixture
def service(chacha_db: CharactersRAGDB) -> VNPlayService:
    return VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        adapter=DeterministicVNPlayTurnAdapter(),
    )


@pytest.fixture
def client(chacha_db: CharactersRAGDB, service: VNPlayService) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(vn_play_router, prefix="/api/v1")

    async def override_user() -> User:
        return User(id=42, username="user-42")

    async def override_chacha_db() -> CharactersRAGDB:
        return chacha_db

    app.dependency_overrides[vn_play_service_dependency] = lambda: service
    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db

    with TestClient(app) as test_client:
        yield test_client


def _ready_session(service: VNPlayService):
    return service.create_session(
        mode="freeform",
        title="Library night",
        primary_character_id=1,
        vn_asset_pack_id=10,
        content_rating="general",
        seed="seed-1",
        settings={},
    )


def _pack_id(chacha_db: CharactersRAGDB) -> int:
    repo = VNAssetPacksRepository(chacha_db)
    pack = repo.create_pack(
        owner_user_id=42,
        primary_character_id=1,
        title="Library Pack",
    )
    return int(pack["id"])


@pytest.mark.asyncio
async def test_save_slot_create_list_patch_delete_and_restore(
    service: VNPlayService,
) -> None:
    session = _ready_session(service)
    await service.submit_turn(
        session.id,
        input_text="First",
        client_scene_version=0,
        idempotency_key="save-slot-first",
    )

    created = service.create_save_slot(
        session.id,
        slot_key="manual-1",
        title="After first",
        metadata={"kind": "manual"},
        idempotency_key="save-slot-create",
    )
    replayed = service.create_save_slot(
        session.id,
        slot_key="manual-1",
        title="After first",
        metadata={"kind": "manual"},
        idempotency_key="save-slot-create",
    )

    assert created["replayed"] is False
    assert replayed == {**created, "replayed": True}
    assert created["slot_key"] == "manual-1"
    assert created["checkpoint_id"] is not None
    assert service.list_save_slots(session.id)[0]["id"] == created["id"]

    updated = service.update_save_slot(
        session.id,
        int(created["id"]),
        title="Renamed",
        metadata={"kind": "manual", "favorite": True},
    )
    assert updated["title"] == "Renamed"
    assert updated["metadata"] == {"kind": "manual", "favorite": True}

    await service.submit_turn(
        session.id,
        input_text="Second",
        client_scene_version=1,
        idempotency_key="save-slot-second",
    )
    restored = service.restore_save_slot(
        session.id,
        int(created["id"]),
        client_scene_version=2,
        idempotency_key="save-slot-restore",
    )
    restored_again = service.restore_save_slot(
        session.id,
        int(created["id"]),
        client_scene_version=2,
        idempotency_key="save-slot-restore",
    )

    assert restored["status"] == "completed"
    assert restored["save_slot_id"] == int(created["id"])
    assert restored["scene_version"] == 3
    assert restored_again == {**restored, "replayed": True}

    service.delete_save_slot(session.id, int(created["id"]))
    assert service.list_save_slots(session.id) == []
    deleted = service.get_save_slot(session.id, int(created["id"]), include_deleted=True)
    assert deleted["deleted"] is True


@pytest.mark.asyncio
async def test_save_slot_idempotency_conflict_and_stale_restore_are_stable(
    service: VNPlayService,
) -> None:
    session = _ready_session(service)
    await service.submit_turn(
        session.id,
        input_text="First",
        client_scene_version=0,
        idempotency_key="save-slot-conflict-first",
    )
    service.create_save_slot(
        session.id,
        slot_key="manual-1",
        title="After first",
        metadata={},
        idempotency_key="save-slot-conflict-create",
    )

    with pytest.raises(VNPlayConflictError, match="idempotency_key_conflict"):
        service.create_save_slot(
            session.id,
            slot_key="manual-2",
            title="Different",
            metadata={},
            idempotency_key="save-slot-conflict-create",
        )

    slot = service.list_save_slots(session.id)[0]
    await service.submit_turn(
        session.id,
        input_text="Second",
        client_scene_version=1,
        idempotency_key="save-slot-conflict-second",
    )

    with pytest.raises(VNPlayConflictError, match="stale_scene_version"):
        service.restore_save_slot(
            session.id,
            int(slot["id"]),
            client_scene_version=1,
            idempotency_key="save-slot-stale-restore",
        )


def test_save_slot_create_rejects_active_turn_before_creating_checkpoint(
    service: VNPlayService,
) -> None:
    session = _ready_session(service)
    turn_request = service.repo.create_turn_request(
        session_id=session.id,
        owner_user_id=service.owner_user_id,
        idempotency_key="save-slot-active-turn-marker",
        request_payload_hash="active-turn-hash",
        base_scene_version=0,
        status=TURN_STATUS_PENDING,
    )
    assert service.repo.try_acquire_turn_lock(
        session_id=session.id,
        owner_user_id=service.owner_user_id,
        turn_request_id=int(turn_request["id"]),
        expected_scene_version=0,
    )

    with pytest.raises(VNPlayConflictError, match="turn_in_progress"):
        service.create_save_slot(
            session.id,
            slot_key="manual-locked",
            title="During active turn",
            metadata={},
            idempotency_key="save-slot-active-turn",
        )

    assert service.list_save_slots(session.id) == []
    assert service.repo.list_checkpoints(session.id, owner_user_id=service.owner_user_id) == []


def test_save_slot_commit_rolls_back_checkpoint_and_slot_on_terminal_failure(
    service: VNPlayService,
) -> None:
    session = _ready_session(service)
    action = service.repo.create_session_action(
        session_id=session.id,
        owner_user_id=service.owner_user_id,
        action_type="save_slot_create",
        idempotency_key="save-slot-atomic-failure",
        request_payload_hash="save-slot-atomic-hash",
    )
    assert service.repo.try_acquire_session_action_lock(
        session_id=session.id,
        owner_user_id=service.owner_user_id,
        action_id=int(action["id"]),
        expected_scene_version=session.scene_version,
    )
    state = service.repo.get_scene_state(session.id, owner_user_id=service.owner_user_id)
    assert state is not None

    def fail_response_payload(save_slot) -> dict:
        raise RuntimeError(f"terminal write failed for save slot {save_slot['id']}")

    with pytest.raises(RuntimeError, match="terminal write failed"):
        service.repo.commit_save_slot_create_action(
            session_id=session.id,
            owner_user_id=service.owner_user_id,
            action_id=int(action["id"]),
            slot_key="manual-atomic",
            title="Atomic failure",
            metadata={},
            event_id=None,
            scene_version=int(state["scene_version"]),
            scene_state_snapshot=dict(state),
            response_payload_factory=fail_response_payload,
        )

    assert service.repo.list_save_slots(session.id, owner_user_id=service.owner_user_id) == []
    assert service.repo.list_checkpoints(session.id, owner_user_id=service.owner_user_id) == []


def test_save_slot_api_create_read_patch_delete_and_restore(
    client: TestClient,
    chacha_db: CharactersRAGDB,
) -> None:
    pack_id = _pack_id(chacha_db)
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "freeform",
            "title": "Library night",
            "primary_character_id": 1,
            "vn_asset_pack_id": pack_id,
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])
    turn_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "First",
            "client_scene_version": 0,
            "idempotency_key": "api-save-slot-first",
        },
    )
    assert turn_response.status_code == 200

    create_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/save-slots",
        json={
            "slot_key": "manual-1",
            "title": "After first",
            "metadata": {"kind": "manual"},
            "idempotency_key": "api-save-slot-create",
        },
    )
    assert create_response.status_code == 201
    slot = create_response.json()
    assert slot["slot_key"] == "manual-1"

    list_response = client.get(f"/api/v1/vn-play/sessions/{session_id}/save-slots")
    assert list_response.status_code == 200
    assert [item["id"] for item in list_response.json()] == [slot["id"]]

    read_response = client.get(f"/api/v1/vn-play/sessions/{session_id}/save-slots/{slot['id']}")
    assert read_response.status_code == 200
    assert read_response.json()["title"] == "After first"

    patch_response = client.patch(
        f"/api/v1/vn-play/sessions/{session_id}/save-slots/{slot['id']}",
        json={"title": "Renamed", "metadata": {"kind": "manual", "favorite": True}},
    )
    assert patch_response.status_code == 200
    assert patch_response.json()["title"] == "Renamed"

    second_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "Second",
            "client_scene_version": 1,
            "idempotency_key": "api-save-slot-second",
        },
    )
    assert second_turn.status_code == 200
    restore_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/save-slots/{slot['id']}/restore",
        json={"client_scene_version": 2, "idempotency_key": "api-save-slot-restore"},
    )
    assert restore_response.status_code == 200
    assert restore_response.json()["save_slot_id"] == slot["id"]
    assert restore_response.json()["scene_version"] == 3

    delete_response = client.delete(f"/api/v1/vn-play/sessions/{session_id}/save-slots/{slot['id']}")
    assert delete_response.status_code == 204
    assert client.get(f"/api/v1/vn-play/sessions/{session_id}/save-slots").json() == []

    path = f"/api/v1/vn-play/sessions/{session_id}/save-slots/{slot['id']}"
    assert client.get(path).status_code == 404
    assert client.patch(path, json={"title": "Too late"}).status_code == 404
    assert client.delete(path).status_code == 204


@pytest.mark.parametrize("other_write", ["delete", "metadata", "rename"])
def test_save_slot_patch_uses_latest_committed_fields(
    service: VNPlayService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other_write: str
) -> None:
    """Commit a second client's write just before the first client's transaction."""
    session = _ready_session(service)
    slot = service.create_save_slot(
        session.id, slot_key="manual", title="Before", metadata={"old": True}, idempotency_key="create"
    )
    slot_id = slot["id"]
    primary = service.repo.db
    transaction = primary.transaction

    def competing_write() -> None:
        other_db = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="other")
        try:
            other = VNPlayService(
                repo=VNPlayRepository.initialized(other_db), owner_user_id=42, adapter=DeterministicVNPlayTurnAdapter()
            )
            if other_write == "delete":
                other.delete_save_slot(session.id, slot_id)
            elif other_write == "metadata":
                other.update_save_slot(session.id, slot_id, metadata={})
            else:
                other.update_save_slot(session.id, slot_id, title="After")
        finally:
            other_db.close_connection()

    def interleave(**kwargs):
        monkeypatch.setattr(primary, "transaction", transaction)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(competing_write).result(timeout=10)
        return transaction(**kwargs)

    monkeypatch.setattr(primary, "transaction", interleave)
    if other_write == "delete":
        with pytest.raises(VNPlayNotFoundError, match="save_slot_not_found"):
            service.update_save_slot(session.id, slot_id, title="After")
        stored = service.get_save_slot(session.id, slot_id, include_deleted=True)
        assert stored["deleted"] is True
        assert stored["title"] == "Before"
    else:
        if other_write == "rename":
            updated = service.update_save_slot(session.id, slot_id, metadata={})
        else:
            updated = service.update_save_slot(session.id, slot_id, title="After")
        assert updated == service.get_save_slot(session.id, slot_id)
        assert (updated["title"], updated["metadata"]) == ("After", {})


def test_deleted_slot_changes_only_on_explicit_replacement(service: VNPlayService) -> None:
    """A rejected patch and a replay leave the tombstone intact."""
    session = _ready_session(service)
    slot = service.create_save_slot(session.id, slot_key="manual", title="First", idempotency_key="create")
    slot_id = slot["id"]
    for owner, session_id in ((43, session.id), (42, session.id + 1)):
        assert (
            service.repo.update_save_slot(slot_id, owner_user_id=owner, session_id=session_id, title="Unrelated")
            is None
        )
    service.delete_save_slot(session.id, slot_id)
    deleted = service.get_save_slot(session.id, slot_id, include_deleted=True)
    with pytest.raises(VNPlayNotFoundError, match="save_slot_not_found"):
        service.update_save_slot(session.id, slot_id, metadata={"late": True})
    replay = service.create_save_slot(session.id, slot_key="manual", title="First", idempotency_key="create")
    assert replay == {**slot, "replayed": True}
    assert service.get_save_slot(session.id, slot_id, include_deleted=True) == deleted
    replacement = service.create_save_slot(session.id, slot_key="manual", title="Second", idempotency_key="replace")
    assert replacement["id"] == slot_id
    assert service.get_save_slot(session.id, slot_id)["title"] == "Second"


@pytest.mark.parametrize("foreign_event", [False, True])
def test_checkpoint_requires_owned_session_and_event(service, foreign_event):
    session = _ready_session(service)
    other = _ready_session(service)
    event = service.repo.append_event(
        session_id=other.id, owner_user_id=42, event_type="scene_changed", event_payload={}
    )
    with pytest.raises(RuntimeError, match="checkpoint_source_not_found"):
        service.repo.create_checkpoint(
            session_id=session.id,
            owner_user_id=42 if foreign_event else 43,
            label="Rejected",
            event_id=event["id"] if foreign_event else None,
            scene_version=0,
            scene_state_snapshot={},
        )
    assert service.repo.list_checkpoints(session.id) == []


@pytest.mark.parametrize("foreign_owner", [False, True])
def test_slot_cannot_repoint_to_another_session_or_owner(service, foreign_owner):
    session = _ready_session(service)
    other = _ready_session(service)
    original = service.create_checkpoint(session.id, label="Original")
    foreign = service.create_checkpoint(other.id, label="Other")
    args = {"session_id": session.id, "slot_key": "manual", "title": "Saved"}
    slot = service.repo.upsert_save_slot(**args, owner_user_id=42, checkpoint_id=original["id"])
    with pytest.raises(RuntimeError, match="checkpoint_not_found"):
        service.repo.upsert_save_slot(
            **args,
            owner_user_id=43 if foreign_owner else 42,
            checkpoint_id=original["id"] if foreign_owner else foreign["id"],
        )
    assert service.repo.get_save_slot(slot["id"]) == slot


def test_restore_rejects_legacy_checkpoint_with_foreign_owner(service, chacha_db):
    session = _ready_session(service)
    slot = service.create_save_slot(
        session.id, slot_key="manual", title="Saved", metadata={}, idempotency_key="save-original"
    )
    with chacha_db.transaction() as conn:
        conn.execute("UPDATE vn_play_checkpoints SET owner_user_id = 43 WHERE session_id = ?", (session.id,))
    with pytest.raises(VNPlayNotFoundError, match="checkpoint_not_found"):
        service.restore_save_slot(
            session.id, slot["id"], client_scene_version=0, idempotency_key="restore-original"
        )
    assert service.get_session(session.id).scene_version == 0


def test_event_cannot_attach_to_another_owners_session(service):
    session = _ready_session(service)
    with pytest.raises(RuntimeError, match="event_session_not_found"):
        service.repo.append_event(session_id=session.id, owner_user_id=43, event_type="scene_changed")


def test_event_lookup_requires_session_and_owner(service):
    session = _ready_session(service)
    other = _ready_session(service)
    event = service.repo.append_event(session_id=session.id, owner_user_id=42, event_type="scene_changed")
    assert service.repo.get_event(event["id"], session_id=other.id, owner_user_id=42) is None
    assert service.repo.get_event(event["id"], session_id=session.id, owner_user_id=43) is None
    assert service.repo.get_event(event["id"], session_id=session.id, owner_user_id=42) == event


def test_branch_cannot_reference_another_sessions_event(service):
    session = _ready_session(service)
    other = _ready_session(service)
    event = service.repo.append_event(session_id=other.id, owner_user_id=42, event_type="scene_changed")
    with pytest.raises(RuntimeError, match="branch_source_not_found"):
        service.repo.create_branch(session_id=session.id, owner_user_id=42, parent_event_id=event["id"])
    assert service.repo.list_branches(session.id, owner_user_id=42) == []
