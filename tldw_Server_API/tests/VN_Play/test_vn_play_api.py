import asyncio
import json
import unittest.mock
from collections.abc import Generator, Iterator
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_auth_principal
from tldw_Server_API.app.api.v1.endpoints.vn_play import (
    _service as vn_play_service_dependency,
    router as vn_play_router,
)
from tldw_Server_API.app.api.v1.schemas.vn_asset_schemas import (
    VNAssetPackCreate,
    VNAssetReadinessResponse,
    VNAssetReviewRequest,
)
from tldw_Server_API.app.api.v1.schemas.vn_play_schemas import (
    VNPlaySessionCreate,
    VNPlayTurnRequest,
)
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNAssetPacks_DB import VNAssetPacksRepository
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import VNProfileSnapshotRepository
from tldw_Server_API.app.core.DB_Management.VNScripts_DB import VNScriptsRepository
from tldw_Server_API.app.core.VN_Assets.service import VNAssetPackService
from tldw_Server_API.app.core.VN_Play import adapters as vn_play_adapters
from tldw_Server_API.app.core.VN_Play.adapters import (
    VNGenerationCallRequest,
    VNGenerationCallResult,
)
from tldw_Server_API.app.core.VN_Play.constants import MODE_SCRIPTED_STORY
from tldw_Server_API.app.core.VN_Play.models import TurnResult
from tldw_Server_API.app.core.VN_Play.service import (
    DeterministicVNPlayTurnAdapter,
    VNPlayService,
    VNPlayTurnContext,
)
from tldw_Server_API.app.core.VN_Scripts.service import VNScriptService
from tldw_Server_API.app.core.Visual_Identities.service import VisualIdentityResolvedAsset


@pytest.fixture
def chacha_db(tmp_path) -> Generator[CharactersRAGDB, None, None]:
    database = CharactersRAGDB(str(tmp_path / "ChaChaNotes.db"), client_id="vn-play-api-test-client")
    yield database
    database.close_connection()


@pytest.fixture
def character_id(chacha_db: CharactersRAGDB) -> int:
    existing_characters, _ = chacha_db.query_character_cards(limit=100)
    for character in existing_characters:
        chacha_db.soft_delete_character_card(int(character["id"]), int(character["version"]))
    return chacha_db.add_character_card(
        {
            "name": "Mira",
            "description": "A careful archivist.",
            "personality": "Patient and exacting.",
            "scenario": "Cataloging an orbital library.",
            "image": "data:image/png;base64,abc123",
        }
    )


@pytest.fixture
def ready_pack_id() -> int:
    return 10


@pytest.fixture
def registered_client(chacha_db: CharactersRAGDB) -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(vn_play_router, prefix="/api/v1")

    async def override_user() -> User:
        return User(id=42, username="user-42")

    async def override_chacha_db() -> CharactersRAGDB:
        return chacha_db

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[get_chacha_db_for_user] = override_chacha_db

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client(registered_client: TestClient, chacha_db: CharactersRAGDB) -> TestClient:
    """Keep the branch and checkpoint smoke tests explicitly deterministic."""

    def smoke_service() -> VNPlayService:
        service = vn_play_service_dependency(db=chacha_db, current_user=User(id=42, username="user-42"))
        service.adapter = DeterministicVNPlayTurnAdapter()
        return service

    app = cast(FastAPI, registered_client.app)
    app.dependency_overrides[vn_play_service_dependency] = smoke_service
    return registered_client


@pytest.fixture
def session_id(client: TestClient, character_id: int, ready_pack_id: int) -> int:
    response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "freeform",
            "title": "Library night",
            "primary_character_id": character_id,
            "vn_asset_pack_id": ready_pack_id,
        },
    )
    assert response.status_code == 201
    return int(response.json()["id"])


def _add_character(
    chacha_db: CharactersRAGDB,
    *,
    name: str,
    description: str = "A careful archivist.",
) -> int:
    character_id = chacha_db.add_character_card(
        {
            "name": name,
            "description": description,
            "personality": "Patient and exacting.",
            "scenario": "Cataloging an orbital library.",
            "tags": ["guide", "archive"],
            "image": "data:image/png;base64,abc123",
        }
    )
    assert character_id is not None
    return int(character_id)


def _create_pack(
    chacha_db: CharactersRAGDB,
    *,
    owner_user_id: int,
    character_id: int,
    title: str = "Mira - Archive Pack",
    content_rating: str = "general",
    ready: bool = True,
) -> int:
    service = VNAssetPackService(chacha_db, owner_user_id=owner_user_id)
    pack = service.create_pack(
        VNAssetPackCreate(
            title=title,
            primary_character_id=character_id,
            content_rating=content_rating,
        )
    )
    slots = service.apply_matrix(pack.id, "starter", {"variant_count": 1})
    if ready:
        repo = VNAssetPacksRepository.initialized(chacha_db)
        for index, slot in enumerate(slots, start=1):
            item = repo.create_item(
                pack_id=pack.id,
                slot_id=slot.id,
                variant_index=0,
                generated_file_id=1000 + index,
                mime_type="image/png",
            )
            service.review_item(item["id"], VNAssetReviewRequest(review_status="approved"))
    return pack.id


def _publish_script_version(
    chacha_db: CharactersRAGDB,
    *,
    owner_user_id: int,
    pack_id: int,
    title: str = "Archive Door Script",
    audio_refs: dict[str, dict[str, Any]] | None = None,
    program: dict[str, Any] | None = None,
) -> dict[str, Any]:
    service = VNScriptService(chacha_db, owner_user_id=owner_user_id)
    script = service.create_script(
        title=title,
        primary_asset_pack_id=pack_id,
        content_rating="general",
    )
    program = program or {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack_id,
        "variables": {},
        "labels": {
            "start": [
                {"op": "narrate", "text": "The archive door hums."},
                {"op": "end"},
            ]
        },
    }
    draft = service.get_draft(int(script["id"]))
    service.replace_draft(
        int(script["id"]),
        if_revision=int(draft["revision"]),
        draft=program,
    )
    return service.publish_script(
        int(script["id"]),
        draft_revision=int(draft["revision"]) + 1,
        label="v1",
        audio_refs=audio_refs,
        idempotency_key=f"publish-{script['id']}",
        acknowledgements=["character_safety_missing"],
    )


class _VisualDirectiveAdapter:
    async def generate_turn(self, context: VNPlayTurnContext) -> TurnResult:
        return TurnResult(
            narrative_text="The library appears.",
            dialogue=[{"speaker": "Narrator", "text": "The library appears."}],
            visual_directives=[
                {"asset_type": "background", "labels": {"location": "library"}},
                {"asset_type": "sprite", "labels": {"emotion": "happy"}},
            ],
            scene_updates={"location_key": "library"},
        )


class _VisualIdentityDirectiveAdapter:
    async def generate_turn(self, context: VNPlayTurnContext) -> TurnResult:
        return TurnResult(
            narrative_text="The hero smiles.",
            dialogue=[{"speaker": "Narrator", "text": "The hero smiles."}],
            visual_directives=[
                {
                    "asset_type": "sprite",
                    "actor_kind": "character",
                    "actor_id": context.session.primary_character_id,
                    "role_id": "hero",
                    "role_label": "Hero",
                    "expression_key": "happy",
                    "override_pack_id": 50,
                    "override_pack_version_id": 60,
                    "allow_override_fallback": True,
                    "labels": {"emotion": "happy"},
                }
            ],
        )


class _FakeVisualIdentityResolver:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.binding_mutations: list[dict[str, object]] = []

    def resolve_expression_asset(self, **kwargs):
        self.calls.append(dict(kwargs))
        return VisualIdentityResolvedAsset(
            actor_kind=str(kwargs["actor_kind"]),
            actor_id=kwargs["actor_id"],
            role_id=kwargs.get("role_id"),
            role_label=kwargs.get("role_label"),
            pack_id=50,
            pack_version_id=60,
            expression_key="happy",
            requested_expression_key=str(kwargs["requested_expression_key"]),
            asset_id=70,
            storage_relpath="visual_identities/hero-happy.webp",
            fallback_reason="requested",
            is_animated=True,
            content_type="image/webp",
            resolution_source="override",
        )

    def upsert_binding(self, **kwargs):
        self.binding_mutations.append(dict(kwargs))
        raise AssertionError("VN casting resolver must not mutate actor bindings")


class _ScriptedGenerationAdapter:
    def __init__(self, raw_content: str | None = None) -> None:
        self.raw_content = raw_content or (
            '{"schema":"narrative_dialogue","narrative":[{"text":"Generated archive beat."}]}'
        )
        self.calls: list[VNGenerationCallRequest] = []

    async def generate(self, request: VNGenerationCallRequest) -> VNGenerationCallResult:
        self.calls.append(request)
        return VNGenerationCallResult(
            raw_content=self.raw_content,
            usage_metadata={"total_tokens": 18},
            response_metadata={"model": "fake-model"},
        )


def _generation_profile_snapshot(chacha_db: CharactersRAGDB) -> dict[str, Any]:
    return VNProfileSnapshotRepository.initialized(chacha_db).create_profile_snapshot(
        owner_user_id=42,
        snapshot_type="generation",
        profile_id="story_default",
        profile_version=1,
        resource_type="script_version",
        resource_id=200,
        definition={
            "provider": "fake",
            "model": "fake-model",
            "moderation_required": False,
            "automatic_generation_batch_cap": 1,
            "supported_output_schemas": ["narrative_dialogue", "choice_set"],
        },
    )


def _scripted_generation_api_client(
    chacha_db: CharactersRAGDB,
    *,
    program: dict[str, Any],
    adapter: _ScriptedGenerationAdapter | None = None,
) -> tuple[TestClient, VNPlayService, int, _ScriptedGenerationAdapter]:
    app = FastAPI()
    app.include_router(vn_play_router, prefix="/api/v1")
    snapshot = _generation_profile_snapshot(chacha_db)
    generation_adapter = adapter or _ScriptedGenerationAdapter()
    service = VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        generation_adapter=generation_adapter,
    )
    row = service.repo.create_session(
        owner_user_id=42,
        mode=MODE_SCRIPTED_STORY,
        title="Scripted generation",
        primary_character_id=1,
        vn_asset_pack_id=10,
        content_rating="general",
        seed="seed-1",
        script_id=100,
        script_version_id=200,
        script_manifest_snapshot_id=300,
        script_policy_snapshot_id=400,
        script_generation_profile_snapshot_id=int(snapshot["id"]),
        script_position={"label": "start", "index": 0},
    )
    version = {
        "id": 200,
        "script_id": 100,
        "generation_profile_snapshot_id": int(snapshot["id"]),
        "generation_profile_snapshots": {"default": int(snapshot["id"])},
        "program": program,
    }
    service._script_version_for_session = lambda session: version  # type: ignore[method-assign]
    service._build_pack_manifest = lambda pack_id: {"assets": {}, "pack_id": pack_id}  # type: ignore[method-assign]

    async def override_user() -> User:
        return User(id=42, username="user-42")

    async def override_service() -> VNPlayService:
        return service

    app.dependency_overrides[get_request_user] = override_user
    app.dependency_overrides[vn_play_service_dependency] = override_service
    return TestClient(app), service, int(row["id"]), generation_adapter


def _create_visual_pack(chacha_db: CharactersRAGDB) -> tuple[int, int, int, int]:
    character_id = _add_character(chacha_db, name="Visual Mira")
    repo = VNAssetPacksRepository.initialized(chacha_db)
    pack = repo.create_pack(
        owner_user_id=42,
        primary_character_id=character_id,
        title="Visual Mira - Archive Pack",
    )
    background_slot = repo.create_slot(
        pack_id=int(pack["id"]),
        asset_type="background",
        slot_key="background.library",
        labels={"location": "library"},
    )
    sprite_slot = repo.create_slot(
        pack_id=int(pack["id"]),
        asset_type="sprite",
        slot_key="sprite.happy",
        labels={"emotion": "happy"},
    )
    background_item = repo.create_item(
        pack_id=int(pack["id"]),
        slot_id=int(background_slot["id"]),
        generated_file_id=2001,
        mime_type="image/png",
        review_status="approved",
    )
    sprite_item = repo.create_item(
        pack_id=int(pack["id"]),
        slot_id=int(sprite_slot["id"]),
        generated_file_id=2002,
        mime_type="image/png",
        review_status="approved",
    )
    return (
        character_id,
        int(pack["id"]),
        int(background_item["id"]),
        int(sprite_item["id"]),
    )


def _create_story_session_with_choice(
    chacha_db: CharactersRAGDB,
    *,
    character_id: int,
    pack_id: int,
) -> int:
    repo = VNPlayRepository.initialized(chacha_db)
    service = VNPlayService(repo=repo, owner_user_id=42)
    session = service.create_session(
        mode="story",
        title="Archive Door",
        primary_character_id=character_id,
        vn_asset_pack_id=pack_id,
        content_rating="general",
        seed="story-seed",
    )
    choice_presented = repo.append_event(
        session_id=session.id,
        owner_user_id=42,
        event_type="choice_presented",
        event_payload={
            "choices": [{"id": "open", "text": "Open the door"}],
            "scene_version": 1,
        },
        source="runtime",
    )
    repo.set_scene_state(
        session_id=session.id,
        owner_user_id=42,
        last_event_id=int(choice_presented["id"]),
        visible_choices=[{"id": "open", "text": "Open the door"}],
        scene_version=1,
    )
    repo.update_session(session.id, {"scene_version": 1}, owner_user_id=42)
    return session.id


def _create_story_session_with_completed_branch(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    *,
    character_id: int,
    pack_id: int,
    idempotency_key: str,
) -> tuple[int, int]:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=pack_id,
    )
    turn_response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/turn",
        json={
            "choice_id": "open",
            "client_scene_version": 1,
            "idempotency_key": idempotency_key,
        },
    )
    assert turn_response.status_code == 200
    branch_id = int(turn_response.json()["current_scene"]["active_branch_node_id"])
    return story_session_id, branch_id


@pytest.mark.parametrize("late_result", [False, True])
def test_turn_and_retry_deadlines_release_lock_and_allow_fast_retry(
    late_result: bool,
    client: TestClient,
    chacha_db: CharactersRAGDB,
    session_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VN_RUNTIME_MODEL_TIMEOUT_SECONDS", "1")
    timeouts: list[int | None] = []
    cancellations = 0

    async def chat(**kwargs: Any) -> dict[str, Any]:
        nonlocal cancellations
        timeouts.append(kwargs.get("timeout"))
        if len(timeouts) <= 2:
            try:
                await asyncio.sleep(3)
            except asyncio.CancelledError:
                cancellations += 1
                if not late_result:
                    raise
        return {"choices": [{"message": {"content": '{"narration":"Back in the library."}'}}]}

    monkeypatch.setattr(vn_play_adapters, "perform_chat_api_call_async", chat)
    service = VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        adapter=vn_play_adapters.ChatVNPlayTurnAdapter(provider="fake", model="story"),
    )
    client.app.dependency_overrides[vn_play_service_dependency] = lambda: service
    base = f"/api/v1/vn-play/sessions/{session_id}"
    for path, payload in (("turn", {"input_text": "Read"}), ("retry-last-turn", {})):
        response = client.post(
            f"{base}/{path}",
            json={"client_scene_version": 0, "idempotency_key": path, **payload},
        )
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "model_failed"
        assert response.json()["detail"]["retryable"] is True
        request = service.repo.get_turn_request_by_key(session_id=session_id, owner_user_id=42, idempotency_key=path)
        assert request is not None and request["status"] == "model_failed"
        assert request["error"]["message"] == "model_timeout"
        assert service.get_session(session_id).active_turn_request_id is None

    assert cancellations == 2
    response = client.post(
        f"{base}/retry-last-turn",
        json={"client_scene_version": 0, "idempotency_key": "fast-retry"},
    )
    assert response.status_code == 200
    assert response.json()["scene_version"] == 1
    assert timeouts == [1, 1, 1]


@pytest.mark.parametrize("late_result", [False, True])
def test_scripted_deadline_finalizes_attempt_without_advancing(
    late_result: bool, chacha_db: CharactersRAGDB, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VN_RUNTIME_MODEL_TIMEOUT_SECONDS", "1")
    cancelled = False
    timeouts: list[int | None] = []

    async def chat(**kwargs: Any) -> dict[str, Any]:
        nonlocal cancelled
        timeouts.append(kwargs.get("timeout"))
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            cancelled = True
            if not late_result:
                raise
        content = '{"schema":"narrative_dialogue","narrative":[{"text":"Too late."}]}'
        return {"choices": [{"message": {"content": content}}]}

    monkeypatch.setattr(vn_play_adapters, "perform_chat_api_call_async", chat)
    client, service, session_id, _ = _scripted_generation_api_client(
        chacha_db,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": 10,
            "variables": {},
            "labels": {"start": [{"op": "generate", "id": "beat", "prompt": "Write"}]},
        },
    )
    service.generation_adapter = vn_play_adapters.ScriptedVNGenerationAdapter()
    response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "slow-generation"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "model_timeout"
    assert cancelled
    assert timeouts == [1]
    assert service.get_session(session_id).scene_version == 0
    generation = service.repo.get_generation_by_point(
        session_id=session_id, owner_user_id=42, generation_point_key="start:0:beat"
    )
    assert generation is not None
    request = service.repo.get_generation_request(int(generation["latest_request_id"]), owner_user_id=42)
    assert request is not None and request["status"] == "failed"
    assert request["provider_call_completed_at"]
    action = service.repo.get_generation_action(int(request["execute_action_id"]), owner_user_id=42)
    assert action is not None and action["status"] == "failed"
    revisions = service.repo.list_generation_revisions(
        session_id=session_id, owner_user_id=42, generation_id=int(generation["id"])
    )
    assert [(r["status"], r["public_error_code"]) for r in revisions] == [("failed", "model_timeout")]


@pytest.mark.asyncio
async def test_caller_cancellation_is_not_a_model_deadline(
    chacha_db: CharactersRAGDB, session_id: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = asyncio.Event()

    async def chat(**kwargs: Any) -> None:
        started.set()
        await asyncio.sleep(3)

    monkeypatch.setattr(vn_play_adapters, "perform_chat_api_call_async", chat)
    service = VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        adapter=vn_play_adapters.ChatVNPlayTurnAdapter(provider="fake", model="story"),
    )
    turn = asyncio.create_task(
        service.submit_turn(session_id, input_text="Read", client_scene_version=0, idempotency_key="cancel")
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn


def test_turn_request_requires_exactly_one_input_field() -> None:
    VNPlayTurnRequest(input_text="hello", client_scene_version=0, idempotency_key="k")

    with pytest.raises(ValidationError):
        VNPlayTurnRequest(
            input_text="hello",
            choice_id="choice-1",
            client_scene_version=0,
            idempotency_key="k",
        )


def test_turn_request_rejects_missing_input_field() -> None:
    with pytest.raises(ValidationError):
        VNPlayTurnRequest(client_scene_version=0, idempotency_key="k")


def test_create_session_defaults_linked_chat_to_read_only() -> None:
    request = VNPlaySessionCreate(
        mode="freeform",
        title="Test",
        primary_character_id=1,
        vn_asset_pack_id=2,
    )

    assert request.linked_chat_mode == "read_only_context"


def test_create_session_rejects_coerced_script_ids() -> None:
    with pytest.raises(ValidationError):
        VNPlaySessionCreate(
            mode="scripted_story",
            title="Test",
            primary_character_id=1,
            vn_asset_pack_id=2,
            script_id="1",
            script_version_id=1,
        )

    with pytest.raises(ValidationError):
        VNPlaySessionCreate(
            mode="scripted_story",
            title="Test",
            primary_character_id=1,
            vn_asset_pack_id=2,
            script_id=1,
            script_version_id="1",
        )


def test_create_session_endpoint_returns_scene_state(
    client: TestClient,
    ready_pack_id: int,
    character_id: int,
) -> None:
    response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "freeform",
            "title": "Library night",
            "primary_character_id": character_id,
            "vn_asset_pack_id": ready_pack_id,
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["mode"] == "freeform"
    assert body["scene_state"]["scene_version"] == 0


@pytest.mark.parametrize("mode", ["freeform", "story"])
def test_registered_turn_persists_provider_result(
    registered_client: TestClient, character_id: int, vn_transport: Any, mode: str
) -> None:
    client = registered_client
    settings = {"provider": "openai", "model": "gpt-4.1-mini"} if mode == "story" else {}
    session = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": mode,
            "title": "Archive",
            "primary_character_id": character_id,
            "vn_asset_pack_id": 10,
            "settings": settings,
        },
    ).json()
    path = f"/api/v1/vn-play/sessions/{session['id']}"
    choices = [{"id": "open", "text": "Enter"}, {"id": "wait", "text": "Wait"}]
    answer: dict[str, Any] = {"narration": "A hidden door appears."}
    turn: dict[str, Any] = {"client_scene_version": 0, "idempotency_key": "first"}
    if mode == "story":
        answer["choices"] = choices
        endpoint = "story/start"
    else:
        turn["input_text"] = "Look around"
        endpoint = "turn"
    vn_transport.replies.append(answer)
    response = client.post(f"{path}/{endpoint}", json=turn)

    assert response.status_code == 200, response.text
    events = client.get(f"{path}/events").json()
    model = next(event for event in events if event["event_type"] == "model_turn")
    assert model["event_payload"]["narrative_text"] == "A hidden door appears."
    assert vn_transport.owners == [42]
    assert vn_transport.payloads[0]["model"] == settings.get("model", "gpt-4o-mini")
    if mode == "story":
        assert response.json()["current_scene"]["visible_choices"] == choices
        vn_transport.replies.append({"narration": "You step inside.", "choices": choices})
        selected = client.post(
            f"{path}/turn",
            json={"client_scene_version": 1, "choice_id": "open", "idempotency_key": "enter"},
        )
        assert selected.status_code == 200, selected.text
        assert selected.json()["current_scene"]["active_branch_node_id"] is not None
        assert vn_transport.owners == [42, 42]


def test_registered_turn_provider_failure_can_be_retried(
    registered_client: TestClient, character_id: int, vn_transport: Any
) -> None:
    client = registered_client
    session = client.post(
        "/api/v1/vn-play/sessions",
        json={"mode": "freeform", "title": "Archive", "primary_character_id": character_id, "vn_asset_pack_id": 10},
    ).json()
    path = f"/api/v1/vn-play/sessions/{session['id']}"
    vn_transport.replies.extend([503, {"narration": "The library opens."}])
    response = client.post(
        f"{path}/turn",
        json={"input_text": "Look around", "client_scene_version": 0, "idempotency_key": "first"},
    )
    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "model_failed"
    assert response.json()["detail"]["retryable"] is True
    failed = client.get(path).json()
    assert failed["scene_version"] == 0
    assert failed["active_turn_request_id"] is None
    retried = client.post(f"{path}/retry-last-turn", json={"client_scene_version": 0, "idempotency_key": "retry"})
    assert retried.status_code == 200, retried.text
    events = client.get(f"{path}/events").json()
    assert [e["event_payload"]["narrative_text"] for e in events if e["event_type"] == "model_turn"] == [
        "The library opens."
    ]
    assert sum(e["event_type"] == "user_turn" for e in events) == 1


def test_story_choice_turn_returns_branch_state(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
    )

    response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/turn",
        json={
            "choice_id": "open",
            "client_scene_version": 1,
            "idempotency_key": "api-story-choice-1",
        },
    )

    assert response.status_code == 200
    body = response.json()
    active_branch_node_id = body["current_scene"]["active_branch_node_id"]
    assert body["status"] == "completed"
    assert body["scene_version"] == 2
    assert isinstance(active_branch_node_id, int)
    choice_selected = next(
        event for event in body["events"] if event["event_type"] == "choice_selected"
    )
    assert choice_selected["branch_node_id"] == active_branch_node_id
    assert body["current_scene"]["visible_choices"] == []


def test_story_start_endpoint_starts_model_story_session(
    client: TestClient,
    character_id: int,
    ready_pack_id: int,
) -> None:
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "story",
            "title": "Model story",
            "primary_character_id": character_id,
            "vn_asset_pack_id": ready_pack_id,
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])

    response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/story/start",
        json={"client_scene_version": 0, "idempotency_key": "api-story-start"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["scene_version"] == 1
    assert body["session"]["mode"] == "story"


def test_story_unknown_choice_returns_invalid_choice_id(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
    )

    response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/turn",
        json={
            "choice_id": "unknown",
            "client_scene_version": 1,
            "idempotency_key": "api-story-choice-unknown",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "invalid_choice_id"


def test_story_retry_completed_turn_returns_not_failed(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
    )
    turn_response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/turn",
        json={
            "choice_id": "open",
            "client_scene_version": 1,
            "idempotency_key": "api-story-choice-completed",
        },
    )
    assert turn_response.status_code == 200

    response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/retry-last-turn",
        json={
            "client_scene_version": 2,
            "idempotency_key": "api-story-retry-completed",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "retry_last_turn_not_failed"


def test_branch_list_keeps_branch_path_list_shape(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
    )
    turn_response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/turn",
        json={
            "choice_id": "open",
            "client_scene_version": 1,
            "idempotency_key": "api-story-choice-branch-path",
        },
    )
    assert turn_response.status_code == 200

    response = client.get(f"/api/v1/vn-play/sessions/{story_session_id}/branches")

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body[0]["branch_path"], list)
    assert body[0]["branch_path"][0]["choice_id"] == "open"


def test_branch_navigation_returns_active_path_and_restore_capability(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id, branch_id = _create_story_session_with_completed_branch(
        client,
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
        idempotency_key="api-branch-navigation-choice",
    )

    response = client.get(
        f"/api/v1/vn-play/sessions/{story_session_id}/branch-navigation"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == story_session_id
    assert body["active_branch_node_id"] == branch_id
    assert body["active_path"] == [
        {
            "branch_id": branch_id,
            "branch_label": "Open the door",
            "choice_id": "open",
            "choice_text": "Open the door",
            "depth": 1,
        }
    ]
    branch = body["branches"][0]
    assert branch["branch_id"] == branch_id
    assert branch["is_active"] is True
    assert branch["is_on_active_path"] is True
    assert branch["restore"]["supported"] is True
    assert branch["restore"]["default_target"] == "branch_latest"
    assert branch["restore"]["targets"]["branch_latest"]["event_id"] is not None
    assert branch["restore"]["targets"]["choice_point"]["event_id"] is not None


def test_branch_events_filter_keeps_existing_list_response_shape(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id, branch_id = _create_story_session_with_completed_branch(
        client,
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
        idempotency_key="api-branch-events-choice",
    )

    response = client.get(
        f"/api/v1/vn-play/sessions/{story_session_id}/events",
        params={
            "branch_id": branch_id,
            "limit": 2,
            "include_descendants": True,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body, list)
    assert 1 <= len(body) <= 2
    assert {event["branch_node_id"] for event in body} == {branch_id}


def test_unfiltered_events_preserve_legacy_unbounded_default(
    client: TestClient,
    session_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_limit: list[int | None] = []

    def list_events_with_metadata(
        self: VNPlayService,
        session_id: int,
        *,
        branch_id: int | None = None,
        after_sequence: int | None = None,
        limit: int | None = None,
        include_descendants: bool = False,
    ) -> dict[str, Any]:
        captured_limit.append(limit)
        return {
            "events": [
                {
                    "id": index,
                    "session_id": session_id,
                    "owner_user_id": self.owner_user_id,
                    "sequence_number": index,
                    "event_type": "model_turn",
                    "event_payload": {"text": f"Event {index}"},
                    "source": "model",
                    "created_at": "2026-05-09T00:00:00Z",
                }
                for index in range(1, 102)
            ],
            "warnings": [],
        }

    monkeypatch.setattr(
        VNPlayService,
        "list_events_with_metadata",
        list_events_with_metadata,
    )

    response = client.get(f"/api/v1/vn-play/sessions/{session_id}/events")

    assert response.status_code == 200
    assert captured_limit == [None]
    assert len(response.json()) == 101


def test_branch_events_default_to_bounded_limit(
    client: TestClient,
    session_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_limit: list[int | None] = []

    def list_events_with_metadata(
        self: VNPlayService,
        session_id: int,
        *,
        branch_id: int | None = None,
        after_sequence: int | None = None,
        limit: int | None = None,
        include_descendants: bool = False,
    ) -> dict[str, Any]:
        captured_limit.append(limit)
        return {"events": [], "warnings": []}

    monkeypatch.setattr(
        VNPlayService,
        "list_events_with_metadata",
        list_events_with_metadata,
    )

    response = client.get(
        f"/api/v1/vn-play/sessions/{session_id}/events",
        params={"branch_id": 7},
    )

    assert response.status_code == 200
    assert captured_limit == [100]


def test_branch_events_warning_header_uses_compact_json(
    client: TestClient,
    session_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warning = {
        "code": "branch_interval_replay_limit_exceeded",
        "severity": "warning",
        "message": "Branch replay was capped.",
        "recoverable": True,
        "branch_id": 7,
    }

    def list_events_with_warning(
        self: VNPlayService,
        session_id: int,
        *,
        branch_id: int | None = None,
        after_sequence: int | None = None,
        limit: int | None = None,
        include_descendants: bool = False,
    ) -> dict[str, Any]:
        return {
            "events": [
                {
                    "id": 100,
                    "session_id": session_id,
                    "owner_user_id": self.owner_user_id,
                    "sequence_number": 4,
                    "event_type": "model_turn",
                    "event_payload": {"text": "Filtered"},
                    "source": "model",
                    "branch_node_id": branch_id,
                    "created_at": "2026-05-09T00:00:00Z",
                }
            ],
            "warnings": [warning],
        }

    monkeypatch.setattr(
        VNPlayService,
        "list_events_with_metadata",
        list_events_with_warning,
    )

    response = client.get(
        f"/api/v1/vn-play/sessions/{session_id}/events",
        params={
            "branch_id": 7,
            "after_sequence": 3,
            "limit": 2,
            "include_descendants": True,
        },
    )

    assert response.status_code == 200
    assert response.json()[0]["branch_node_id"] == 7
    assert json.loads(response.headers["X-VN-Play-Warnings"]) == [warning]
    assert ": " not in response.headers["X-VN-Play-Warnings"]
    assert ", " not in response.headers["X-VN-Play-Warnings"]


def test_branch_restore_returns_response_shape_and_replays_idempotently(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id, branch_id = _create_story_session_with_completed_branch(
        client,
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
        idempotency_key="api-branch-restore-choice",
    )
    payload = {
        "client_scene_version": 2,
        "idempotency_key": "api-branch-restore",
    }

    first = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/branches/{branch_id}/restore",
        json=payload,
    )
    second = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/branches/{branch_id}/restore",
        json=payload,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    first_body = first.json()
    second_body = second.json()
    assert first_body["status"] == "completed"
    assert first_body["replayed"] is False
    assert first_body["branch_id"] == branch_id
    assert first_body["target"] == "branch_latest"
    assert first_body["scene_version"] == 3
    assert first_body["session"]["id"] == story_session_id
    assert first_body["current_scene"]["scene_version"] == 3
    assert first_body["branch_navigation"]["active_branch_node_id"] == branch_id
    assert second_body == {**first_body, "replayed": True}


def test_branch_restore_stale_scene_version_returns_conflict(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id, branch_id = _create_story_session_with_completed_branch(
        client,
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
        idempotency_key="api-branch-restore-stale-choice",
    )

    response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/branches/{branch_id}/restore",
        json={
            "client_scene_version": 1,
            "idempotency_key": "api-branch-restore-stale",
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "stale_scene_version"


def test_branch_restore_missing_branch_returns_branch_not_found(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    ready_pack_id: int,
) -> None:
    story_session_id = _create_story_session_with_choice(
        chacha_db,
        character_id=character_id,
        pack_id=ready_pack_id,
    )

    response = client.post(
        f"/api/v1/vn-play/sessions/{story_session_id}/branches/9999/restore",
        json={
            "client_scene_version": 1,
            "idempotency_key": "api-branch-restore-missing",
        },
    )

    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "branch_not_found"


def test_checkpoint_restore_passes_idempotency_key_and_replays(
    client: TestClient,
    session_id: int,
) -> None:
    first_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "First",
            "client_scene_version": 0,
            "idempotency_key": "api-checkpoint-first-turn",
        },
    )
    assert first_turn.status_code == 200
    checkpoint = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/checkpoint",
        json={"label": "First"},
    )
    assert checkpoint.status_code == 200
    second_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "Second",
            "client_scene_version": 1,
            "idempotency_key": "api-checkpoint-second-turn",
        },
    )
    assert second_turn.status_code == 200
    restore_payload = {
        "checkpoint_id": checkpoint.json()["id"],
        "client_scene_version": second_turn.json()["scene_version"],
        "idempotency_key": "api-checkpoint-restore",
    }

    first_restore = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/restore",
        json=restore_payload,
    )
    assert first_restore.status_code == 200
    first_restore_body = first_restore.json()
    assert first_restore_body["scene_version"] == 3

    third_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "Third",
            "client_scene_version": first_restore_body["scene_version"],
            "idempotency_key": "api-checkpoint-third-turn",
        },
    )
    assert third_turn.status_code == 200
    assert third_turn.json()["scene_version"] == 4

    second_restore = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/restore",
        json=restore_payload,
    )

    assert second_restore.status_code == 200
    assert second_restore.json() == first_restore_body


def test_checkpoint_restore_rejects_stale_client_scene_version(
    client: TestClient,
    session_id: int,
) -> None:
    first_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "First",
            "client_scene_version": 0,
            "idempotency_key": "api-checkpoint-stale-first-turn",
        },
    )
    assert first_turn.status_code == 200
    checkpoint = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/checkpoint",
        json={"label": "First"},
    )
    assert checkpoint.status_code == 200
    second_turn = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "Second",
            "client_scene_version": 1,
            "idempotency_key": "api-checkpoint-stale-second-turn",
        },
    )
    assert second_turn.status_code == 200

    stale_restore = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/restore",
        json={
            "checkpoint_id": checkpoint.json()["id"],
            "client_scene_version": 1,
            "idempotency_key": "api-checkpoint-stale-restore",
        },
    )

    assert stale_restore.status_code == 409
    assert stale_restore.json()["detail"]["code"] == "stale_scene_version"


@pytest.mark.asyncio
async def test_session_response_includes_resolved_scene_assets(
    client: TestClient,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id, pack_id, background_item_id, sprite_item_id = _create_visual_pack(chacha_db)
    service = VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        adapter=_VisualDirectiveAdapter(),
    )
    session = service.create_session(
        mode="freeform",
        title="Visual library",
        primary_character_id=character_id,
        vn_asset_pack_id=pack_id,
        seed="seed-1",
    )
    await service.submit_turn(
        session.id,
        input_text="Look around",
        client_scene_version=0,
        idempotency_key="visual-api-turn-1",
    )

    response = client.get(f"/api/v1/vn-play/sessions/{session.id}")

    assert response.status_code == 200
    body = response.json()
    assert body["scene_state"]["background"]["item_id"] == background_item_id
    assert body["scene_state"]["background"]["content_url"].endswith(
        f"/items/{background_item_id}/content"
    )
    assert body["scene_state"]["active_sprites"][0]["item_id"] == sprite_item_id
    assert body["scene_state"]["active_sprites"][0]["content_url"].endswith(
        f"/items/{sprite_item_id}/content"
    )


@pytest.mark.unit
def test_session_response_includes_visual_identity_cast_sprite(
    client: TestClient,
    chacha_db: CharactersRAGDB,
) -> None:
    character_id, pack_id, _, _ = _create_visual_pack(chacha_db)
    visual_identity_resolver = _FakeVisualIdentityResolver()
    service = VNPlayService(
        repo=VNPlayRepository.initialized(chacha_db),
        owner_user_id=42,
        adapter=_VisualIdentityDirectiveAdapter(),
        visual_identity_service=visual_identity_resolver,
    )
    session = service.create_session(
        mode="freeform",
        title="Visual identity casting",
        primary_character_id=character_id,
        vn_asset_pack_id=pack_id,
        seed="seed-vi",
    )
    asyncio.run(
        service.submit_turn(
            session.id,
            input_text="Smile",
            client_scene_version=0,
            idempotency_key="visual-identity-cast-turn-1",
        )
    )

    response = client.get(f"/api/v1/vn-play/sessions/{session.id}")

    assert response.status_code == 200
    body = response.json()
    assert visual_identity_resolver.binding_mutations == []
    assert visual_identity_resolver.calls == [
        {
            "actor_kind": "character",
            "actor_id": character_id,
            "requested_expression_key": "happy",
            "manual_override_expression_key": None,
            "mood_expression_key": None,
            "role_id": "hero",
            "role_label": "Hero",
            "override_pack_id": 50,
            "override_pack_version_id": 60,
            "allow_override_fallback": True,
        }
    ]
    sprite = body["scene_state"]["active_sprites"][0]
    assert sprite["source"] == "visual_identity"
    assert sprite["content_url"].endswith(
        "/api/v1/visual-identities/packs/50/assets/70/content"
    )
    assert sprite["metadata"]["visual_identity"]["role_id"] == "hero"
    assert sprite["metadata"]["visual_identity"]["resolution_source"] == "override"


def test_setup_options_returns_selector_safe_character_and_pack(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["selected_character"]["id"] == character_id
    assert body["selected_character"]["has_image"] is True
    assert body["characters"][0]["name"] == "Mira"
    assert body["asset_packs"][0]["title"] == "Mira - Archive Pack"
    assert body["asset_packs"][0]["ready"] is True
    assert body["asset_packs"][0]["compatibility"]["status"] == "compatible"
    assert body["asset_packs"][0]["warning_summary"]["requires_acknowledgement"] is False
    assert body["pagination"]["characters"]["limit"] == 25
    assert body["pagination"]["asset_packs"]["limit"] == 25
    assert "image" not in body["characters"][0]
    assert "image_base64" not in body["characters"][0]


def test_setup_options_returns_script_versions_for_scripted_story(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?mode=scripted_story&selected_character_id={character_id}"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["defaults"]["mode"] == "scripted_story"
    assert body["defaults"]["script_version_id"] == published["version_id"]
    assert body["defaults"]["asset_pack_id"] == pack_id
    assert body["defaults"]["policy_profile_id"] == "local_default"
    assert body["defaults"]["generation_profile_id"] == "story_default"
    script_option = body["script_versions"][0]
    assert script_option["id"] == published["version_id"]
    assert script_option["asset_pack_id"] == pack_id
    assert script_option["ready"] is True
    assert script_option["recommended"] is False
    assert script_option["warning_summary"]["requires_acknowledgement"] is True
    warning_codes = {
        warning["code"]
        for warning in script_option["warning_summary"]["warnings"]
    }
    assert "character_safety_missing" in warning_codes


@pytest.mark.parametrize("off_page", [False, True])
def test_setup_options_share_reads_only_within_one_response(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
    off_page: bool,
) -> None:
    """Even a whole page of scripts should share their pack and frozen profiles."""
    pack_id = _create_pack(chacha_db, owner_user_id=42, character_id=character_id)
    _publish_script_version(chacha_db, owner_user_id=42, pack_id=pack_id)
    (version,) = VNScriptsRepository.initialized(chacha_db).list_latest_versions_for_setup(owner_user_id=42)
    versions = [dict(version, id=i, script_id=i) for i in range(1, 26)]
    monkeypatch.setattr(VNScriptsRepository, "list_latest_versions_for_setup", lambda self, **kwargs: versions)
    with (
        unittest.mock.patch.object(
            VNAssetPackService, "get_readiness", autospec=True, side_effect=VNAssetPackService.get_readiness
        ) as readiness,
        unittest.mock.patch.object(VNAssetPackService, "get_pack", autospec=True, side_effect=VNAssetPackService.get_pack) as packs,
        unittest.mock.patch.object(
            VNProfileSnapshotRepository,
            "get_profile_snapshot",
            autospec=True,
            side_effect=VNProfileSnapshotRepository.get_profile_snapshot,
        ) as snapshots,
        unittest.mock.patch.object(chacha_db, "get_character_card_by_id", wraps=chacha_db.get_character_card_by_id) as characters,
    ):
        for request_count in (1, 2):
            response = client.get(
                "/api/v1/vn-play/setup-options",
                params={"mode": "scripted_story", "pack_offset": int(off_page)},
            )
            assert response.status_code == 200
            body = response.json()
            assert bool(body["asset_packs"]) is not off_page
            assert [s["id"] for s in body["script_versions"] if s["ready"]] == list(range(1, 26))
            assert (readiness.call_count, packs.call_count, snapshots.call_count) == (
                request_count,
                request_count if off_page else 0,
                2 * request_count,
            )
            assert characters.call_count == request_count
            assert {call.args[1] for call in snapshots.call_args_list} == {
                version["policy_snapshot_id"],
                version["generation_profile_snapshot_id"],
            }


def test_setup_options_keep_pack_provenance_and_script_warnings_separate(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readiness may be shared, but script requirements vary even on the same pack."""
    pack_id = _create_pack(chacha_db, owner_user_id=42, character_id=character_id)
    other_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=_add_character(chacha_db, name="Zara"),
        title="Zara draft",
        ready=False,
    )
    _publish_script_version(chacha_db, owner_user_id=42, pack_id=pack_id)
    (version,) = VNScriptsRepository.initialized(chacha_db).list_latest_versions_for_setup(owner_user_id=42)
    alternate = VNProfileSnapshotRepository.initialized(chacha_db).create_profile_snapshot(
        owner_user_id=42,
        snapshot_type="generation",
        profile_id="alternate",
        profile_version=1,
        resource_type="script_version",
        resource_id=2,
        definition={"provider_class": "remote", "supported_output_schemas": ["choice_set"]},
    )
    op = {"op": "generate", "profile_key": "other", "output_schema": "scene_update"}
    program = {"labels": {"start": [op]}}
    versions = [
        dict(version, id=1, script_id=1, asset_pack_id=other_id),
        dict(version, id=2, script_id=2, program=program, generation_profile_snapshots={"other": alternate["id"]}),
        dict(version, id=3, script_id=3),
        dict(version, id=4, script_id=4, program=program, generation_profile_snapshots={"other": 99999}),
        dict(
            version, id=5, script_id=5, generation_profile_snapshots={}, generation_profile_snapshot_id=alternate["id"]
        ),
    ]
    monkeypatch.setattr(VNScriptsRepository, "list_latest_versions_for_setup", lambda self, **kwargs: versions)
    monkeypatch.setattr(
        VNAssetPacksRepository,
        "latest_completed_import_provenance_by_pack_ids",
        lambda self, **kwargs: {pack_id: {"trust_mode": "untrusted_import"}},
    )

    response = client.get(
        "/api/v1/vn-play/setup-options",
        params={"mode": "scripted_story", "selected_character_id": character_id},
    )
    assert response.status_code == 200
    body = response.json()
    first, second = body["asset_packs"]
    assert (first["id"], first["trust_level"]) == (pack_id, "untrusted_import")
    assert (second["id"], second["trust_level"]) == (other_id, "local")
    scripts = body["script_versions"]
    assert [(s["id"], s["ready"]) for s in scripts] == [(3, True), (5, True), (1, False), (2, False), (4, False)]
    assert [s["provider_class"] for s in scripts[:2]] == ["local", "remote"]
    codes = {s["id"]: {w["code"] for w in s["warning_summary"]["warnings"]} for s in scripts}
    assert codes[3] == {"character_safety_missing"}
    assert {"pack_not_ready", "pack_character_mismatch"} <= codes[1]
    assert "generation_profile_output_schema_unavailable" in codes[2]
    assert "generation_profile_snapshot_unavailable" in codes[4]


def test_setup_options_exposes_script_generation_runtime_metadata(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": pack_id,
            "variables": {},
            "labels": {
                "start": [
                    {
                        "op": "generate",
                        "id": "choice",
                        "prompt": "Create a branch choice.",
                        "output_schema": "choice_set",
                        "requires_user_confirm": True,
                        "on_generated_choice": "after",
                    }
                ],
                "after": [{"op": "end"}],
            },
        },
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?mode=scripted_story&selected_character_id={character_id}"
    )

    assert response.status_code == 200
    script_option = response.json()["script_versions"][0]
    assert script_option["id"] == published["version_id"]
    assert script_option["generation_profile_key"] == "default"
    assert script_option["generation_profile_snapshot_id"] == published[
        "generation_profile_snapshot_id"
    ]
    assert script_option["generation_profile_snapshot_immutable"] is True
    assert script_option["provider_class"] == "local"
    assert script_option["max_automatic_generation_batch_count"] == 1
    assert script_option["moderation_required"] is False
    assert script_option["estimated_cost_class"] is None
    assert script_option["supported_output_schemas"] == [
        "choice_set",
        "narrative_dialogue",
        "scene_update",
    ]
    assert script_option["dynamic_choice_support"] is True
    assert script_option["scene_update_support"] is False
    assert script_option["confirmation_required"] is True


def test_setup_options_warns_when_generation_profile_snapshot_is_missing(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": pack_id,
            "variables": {},
            "labels": {
                "start": [
                    {"op": "generate", "id": "line", "prompt": "Write a line."},
                    {"op": "end"},
                ]
            },
        },
    )
    chacha_db.execute_query(
        """
        UPDATE vn_script_versions
        SET generation_profile_snapshot_id = ?
        WHERE id = ?
        """,
        (999999, published["version_id"]),
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?mode=scripted_story&selected_character_id={character_id}"
    )

    assert response.status_code == 200
    script_option = response.json()["script_versions"][0]
    assert script_option["ready"] is False
    warning_codes = {
        warning["code"]
        for warning in script_option["warning_summary"]["warnings"]
    }
    assert "generation_profile_snapshot_unavailable" in warning_codes


def test_setup_options_handles_unset_generation_profile_snapshot_id(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": pack_id,
            "variables": {},
            "labels": {
                "start": [
                    {"op": "generate", "id": "line", "prompt": "Write a line."},
                    {"op": "end"},
                ]
            },
        },
    )
    original_list_versions = VNScriptsRepository.list_latest_versions_for_setup

    def list_versions_with_missing_generation_snapshot(
        self: VNScriptsRepository,
        *args: Any,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        rows = original_list_versions(self, *args, **kwargs)
        assert rows
        row = dict(rows[0])
        row["generation_profile_snapshot_id"] = None
        row["generation_profile_snapshots"] = {}
        return [row]

    monkeypatch.setattr(
        VNScriptsRepository,
        "list_latest_versions_for_setup",
        list_versions_with_missing_generation_snapshot,
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?mode=scripted_story&selected_character_id={character_id}"
    )

    assert response.status_code == 200
    script_option = response.json()["script_versions"][0]
    assert script_option["ready"] is False
    assert script_option["generation_profile_snapshot_id"] is None
    warning_codes = {
        warning["code"]
        for warning in script_option["warning_summary"]["warnings"]
    }
    assert "generation_profile_snapshot_missing" in warning_codes


def test_setup_options_returns_script_empty_state_for_scripted_story(
    client: TestClient,
) -> None:
    response = client.get("/api/v1/vn-play/setup-options?mode=scripted_story")

    assert response.status_code == 200
    empty_states = {state["code"]: state for state in response.json()["empty_states"]}
    assert empty_states["no_script_versions"]["scope"] == "global"


def test_scripted_story_session_pins_script_version_snapshots_and_policy_ack(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
    )
    request_body = {
        "mode": "scripted_story",
        "title": "Scripted archive door",
        "primary_character_id": character_id,
        "vn_asset_pack_id": pack_id,
        "script_id": published["script_id"],
        "script_version_id": published["version_id"],
    }

    blocked = client.post("/api/v1/vn-play/sessions", json=request_body)

    assert blocked.status_code == 400
    assert blocked.json()["detail"]["code"] == "script_session_acknowledgement_required"

    response = client.post(
        "/api/v1/vn-play/sessions",
        json={**request_body, "acknowledgements": ["character_safety_missing"]},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["mode"] == "scripted_story"
    assert body["script_id"] == published["script_id"]
    assert body["script_version_id"] == published["version_id"]
    assert body["script_manifest_snapshot_id"] == published["manifest_snapshot_id"]
    assert body["script_policy_snapshot_id"] == published["policy_snapshot_id"]
    assert body["script_generation_profile_snapshot_id"] == published[
        "generation_profile_snapshot_id"
    ]
    assert "progress_token" in body["script_position"]
    assert "label" not in body["script_position"]


def test_scripted_story_session_rejects_request_metadata_mismatch(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
    )
    other_character_id = _add_character(chacha_db, name="Other Mira")
    base_body = {
        "mode": "scripted_story",
        "title": "Scripted archive door",
        "primary_character_id": character_id,
        "vn_asset_pack_id": pack_id,
        "script_id": published["script_id"],
        "script_version_id": published["version_id"],
        "acknowledgements": ["character_safety_missing"],
    }

    character_mismatch = client.post(
        "/api/v1/vn-play/sessions",
        json={**base_body, "primary_character_id": other_character_id},
    )
    rating_mismatch = client.post(
        "/api/v1/vn-play/sessions",
        json={**base_body, "content_rating": "mature"},
    )

    assert character_mismatch.status_code == 400
    assert character_mismatch.json()["detail"]["code"] == "script_primary_character_mismatch"
    assert rating_mismatch.status_code == 400
    assert rating_mismatch.json()["detail"]["code"] == "script_content_rating_mismatch"


@pytest.mark.parametrize("revoked", [False, True])
def test_published_script_cues_survive_replay_and_restore(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    revoked: bool,
) -> None:
    from tldw_Server_API.app.core.VN_Play.state import derive_scene_state
    from tldw_Server_API.app.services import storage_quota_service

    character, pack, background, sprite = _create_visual_pack(chacha_db)
    repo = VNAssetPacksRepository.initialized(chacha_db)
    cg_slot = repo.create_slot(pack_id=pack, asset_type="cg", slot_key="cg.page", labels={})
    cg = repo.create_item(
        pack_id=pack,
        slot_id=int(cg_slot["id"]),
        generated_file_id=2003,
        mime_type="image/png",
        review_status="approved",
    )
    track = {"generated_file_id": 705, "mime_type": "audio/ogg", "owner_user_id": 42}
    program = {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack,
        "variables": {},
        "media_refs": {"theme": {"generated_file_id": 705}},
        "labels": {
            "start": [
                {"op": "set_background", "slot_key": "background.library"},
                {"op": "show_sprite", "slot_key": "sprite.happy"},
                {"op": "play_bgm", "media_ref": "theme"},
                {"op": "narrate", "text": "A page turns."},
                {"op": "play_sfx", "media_ref": "theme"},
                {"op": "voice_cue", "media_ref": "theme"},
                {"op": "say", "speaker": "Guide", "text": "Ready?"},
                {
                    "op": "choice",
                    "id": "question",
                    "choices": [
                        {"id": "leave", "text": "Leave", "target": "leave"},
                        {"id": "stay", "text": "Stay", "target": "stay"},
                    ],
                },
            ],
            "leave": [
                {"op": "hide_sprite"},
                {"op": "show_sprite", "slot_key": "sprite.happy"},
                {"op": "clear_visuals"},
                {"op": "stop_bgm"},
                {"op": "end"},
            ],
            "stay": [
                {"op": "hide_sprite", "slot_key": "sprite.happy"},
                {"op": "show_cg", "slot_key": "cg.page"},
                {"op": "end"},
            ],
        },
    }
    published = _publish_script_version(
        chacha_db, owner_user_id=42, pack_id=pack, program=program, audio_refs={"theme": track}
    )
    created = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Paper",
            "primary_character_id": character,
            "vn_asset_pack_id": pack,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert created.status_code == 201, created.text
    session_id = created.json()["id"]
    url = f"/api/v1/vn-play/sessions/{session_id}"
    reads: list[list[int]] = []

    class Files:
        async def get_generated_files_repo(self) -> "Files":
            return self

        async def get_files_by_ids(self, ids: list[int]) -> list[dict[str, Any]]:
            reads.append(ids)
            return [{"id": 705, "user_id": 99 if revoked else 42, "mime_type": "audio/ogg"}]

    async def storage() -> Files:
        return Files()

    monkeypatch.setattr(storage_quota_service, "get_storage_service", storage)
    if revoked:
        VNAssetPackService(chacha_db, owner_user_id=42).review_item(
            background, VNAssetReviewRequest(review_status="rejected")
        )

    def action(path: str, version: int, **extra: Any) -> dict[str, Any]:
        response = client.post(
            f"{url}/{path}",
            json={"client_scene_version": version, "idempotency_key": f"cue-{version}", **extra},
        )
        assert response.status_code == 200, response.text
        return response.json()

    first = action("script/advance", 0)
    scene = first["current_scene"]
    assert [item["item_id"] for item in scene["active_sprites"]] == [sprite]
    assert first["script_state"]["waiting_choice"]["id"] == "question"
    assert reads == [[705]]
    if revoked:
        assert scene["current_background_item_id"] is None
        assert scene["current_bgm"] is None
        assert [warning["code"] for warning in first["warnings"]] == [
            "visual_directive_rejected",
            "audio_directive_rejected",
            "audio_directive_rejected",
            "audio_directive_rejected",
        ]
        assert "705" not in json.dumps([e["event_payload"].get("directive") for e in first["events"]])
        return

    assert scene["background"]["item_id"] == background
    assert scene["current_bgm"] == {"media_ref": "theme", "generated_file_id": 705}
    audio = [
        event["event_payload"]["directive"]
        for event in first["events"]
        if event["event_type"] == "audio_directive_applied"
    ]
    assert [cue["op"] for cue in audio] == ["play_bgm", "play_sfx", "voice_cue"]
    assert [cue["dialogue_index"] for cue in audio] == [0, 1, 1]
    turns = [e for e in first["events"] if e["event_type"] == "model_turn"]
    assert len(turns) == 1
    assert [line["text"] for line in turns[0]["event_payload"]["dialogue"]] == ["A page turns.", "Ready?"]
    assert action("script/advance", 0)["events"] == first["events"]
    checkpoint = client.post(f"{url}/checkpoint", json={"label": "Question"}).json()
    left = action("script/choices/leave", 1)
    after_hide = derive_scene_state(first["events"] + left["events"][:2])
    assert after_hide.active_sprite_items == []
    assert after_hide.current_background_item_id == background
    assert left["current_scene"]["current_bgm"] is None
    assert left["current_scene"]["current_background_item_id"] is None
    assert left["current_scene"]["active_sprite_items"] == []
    assert left["script_state"]["ended"] is True
    for version in (2, 4):
        restored = action("restore", version, checkpoint_id=checkpoint["id"])["current_scene"]
        assert restored["current_bgm"] == scene["current_bgm"]
        assert restored["active_sprite_items"] == scene["active_sprite_items"]
        stayed = action("script/choices/stay", version + 1)["current_scene"]
        assert stayed["active_sprite_items"] == []
        assert stayed["background"]["item_id"] == cg["id"]
        assert stayed["current_bgm"] == scene["current_bgm"]
    events = VNPlayRepository.initialized(chacha_db).list_events(session_id)
    replay = derive_scene_state(events)
    assert replay.current_bgm == scene["current_bgm"]
    assert replay.current_background_item_id == cg["id"]
    assert replay.active_sprite_items == []
    assert sum(e["event_type"] == "audio_directive_applied" for e in events) == 4
    assert reads == [[705]]


def test_scripted_story_runtime_starts_and_advances_visible_choice(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    program = {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack_id,
        "variables": {
            "trust": {"type": "integer", "default": 0, "public": True},
            "secret": {"type": "string", "default": "sealed", "public": False},
            "roll": {"type": "integer", "default": 0, "public": True},
        },
        "labels": {
            "start": [
                {"op": "narrate", "text": "The archive door hums."},
                {"op": "say", "speaker": "Mira", "text": "Which way?"},
                {"op": "set", "var": "trust", "value": 1},
                {"op": "random", "id": "door-roll", "var": "roll", "min": 1, "max": 6},
                {
                    "op": "choice",
                    "id": "door",
                    "choices": [
                        {"id": "open", "text": "Open it", "target": "open"},
                        {"id": "wait", "text": "Wait", "target": "wait"},
                    ],
                },
            ],
            "open": [
                {"op": "narrate", "text": "The door slides open."},
                {"op": "end"},
            ],
            "wait": [
                {"op": "narrate", "text": "The door keeps humming."},
                {"op": "end"},
            ],
        },
    }
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program=program,
    )
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Scripted archive door",
            "primary_character_id": character_id,
            "vn_asset_pack_id": pack_id,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])

    turn_bypass = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={
            "input_text": "Bypass the script",
            "client_scene_version": 0,
            "idempotency_key": "script-turn-bypass",
        },
    )
    assert turn_bypass.status_code == 400
    assert turn_bypass.json()["detail"]["code"] == "scripted_story_turn_not_allowed"

    alias_session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Scripted archive door alias",
            "primary_character_id": character_id,
            "vn_asset_pack_id": pack_id,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert alias_session_response.status_code == 201
    alias_session_id = int(alias_session_response.json()["id"])
    alias_start = client.post(
        f"/api/v1/vn-play/sessions/{alias_session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "start-script-alias"},
    )
    assert alias_start.status_code == 200
    assert alias_start.json()["script_state"]["waiting_choice"]["id"] == "door"
    assert "target" not in alias_start.json()["script_state"]["waiting_choice"]["choices"][0]

    start = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/story/start",
        json={"client_scene_version": 0, "idempotency_key": "start-script"},
    )

    assert start.status_code == 200
    start_body = start.json()
    assert start_body["scene_version"] == 1
    assert "progress_token" in start_body["script_state"]["position"]
    assert "label" not in start_body["script_state"]["position"]
    assert start_body["script_state"]["variables"]["trust"] == 1
    assert 1 <= start_body["script_state"]["variables"]["roll"] <= 6
    assert "secret" not in start_body["script_state"]["variables"]
    assert [
        choice["id"] for choice in start_body["current_scene"]["visible_choices"]
    ] == ["open", "wait"]
    assert "target" not in start_body["current_scene"]["visible_choices"][0]
    scene_changed = next(
        event for event in start_body["events"] if event["event_type"] == "scene_state_changed"
    )
    assert scene_changed["event_payload"]["random_results"][0]["id"] == "door-roll"

    state = client.get(f"/api/v1/vn-play/sessions/{session_id}/script/state")
    assert state.status_code == 200
    state_body = state.json()
    assert state_body["waiting_choice"]["id"] == "door"
    assert "label" not in state_body["position"]

    debug_state = client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/debug-state"
    )
    assert debug_state.status_code == 200
    debug_body = debug_state.json()
    assert debug_body["script_version_id"] == published["version_id"]
    assert debug_body["position"]["label"] == "start"
    assert debug_body["position"]["index"] == 4
    assert debug_body["program"]["entry_label"] == "start"
    openapi = client.get("/openapi.json").json()
    debug_schema = openapi["paths"][
        "/api/v1/vn-play/sessions/{session_id}/script/debug-state"
    ]["get"]["responses"]["200"]["content"]["application/json"]["schema"]
    assert debug_schema["$ref"].endswith("/VNPlayScriptDebugStateResponse")

    replay = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/story/start",
        json={"client_scene_version": 0, "idempotency_key": "start-script"},
    )
    assert replay.status_code == 200
    assert replay.json()["replayed"] is True
    assert replay.json()["scene_version"] == 1
    assert replay.json()["script_state"]["variables"]["roll"] == start_body[
        "script_state"
    ]["variables"]["roll"]

    blocked_advance = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 1, "idempotency_key": "blocked-at-choice"},
    )
    assert blocked_advance.status_code == 409
    assert blocked_advance.json()["detail"]["code"] == "script_advance_blocked"

    choice = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/choices/open",
        json={"client_scene_version": 1, "idempotency_key": "choose-open"},
    )

    assert choice.status_code == 200
    choice_body = choice.json()
    assert choice_body["scene_version"] == 2
    assert "label" not in choice_body["script_state"]["position"]
    assert choice_body["script_state"]["ended"] is True
    assert choice_body["script_state"]["variables"]["trust"] == 1
    assert choice_body["current_scene"]["visible_choices"] == []

    ended_advance = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 2, "idempotency_key": "blocked-at-end"},
    )
    assert ended_advance.status_code == 409
    assert ended_advance.json()["detail"]["code"] == "script_ended"


def test_scripted_story_save_slot_restore_restores_script_cursor(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    program = {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack_id,
        "variables": {},
        "labels": {
            "start": [
                {
                    "op": "choice",
                    "id": "door",
                    "choices": [
                        {"id": "open", "text": "Open it", "target": "open"},
                        {"id": "wait", "text": "Wait", "target": "wait"},
                    ],
                },
            ],
            "open": [{"op": "end"}],
            "wait": [{"op": "end"}],
        },
    }
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program=program,
    )
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Scripted save slot",
            "primary_character_id": character_id,
            "vn_asset_pack_id": pack_id,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])
    assert client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "restore-start"},
    ).status_code == 200
    save_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/save-slots",
        json={
            "slot_key": "choice",
            "title": "At choice",
            "idempotency_key": "script-save-slot",
        },
    )
    assert save_response.status_code == 201
    save_slot_id = int(save_response.json()["id"])
    assert client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/choices/open",
        json={"client_scene_version": 1, "idempotency_key": "restore-open"},
    ).status_code == 200

    restore_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/save-slots/{save_slot_id}/restore",
        json={"client_scene_version": 2, "idempotency_key": "restore-choice"},
    )
    assert restore_response.status_code == 200
    debug_state = client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/debug-state"
    ).json()
    assert debug_state["position"]["label"] == "start"
    assert debug_state["position"]["waiting_choice_id"] == "door"

    wait_response = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/choices/wait",
        json={"client_scene_version": 3, "idempotency_key": "restore-wait"},
    )
    assert wait_response.status_code == 200
    assert wait_response.json()["script_state"]["ended"] is True


def test_scripted_story_generate_and_regenerate_persist_replayable_events(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    program = {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack_id,
        "variables": {},
        "labels": {
            "start": [
                {
                    "op": "generate",
                    "id": "intro-beat",
                    "prompt": "Introduce the archive door",
                    "text": "The generated archive beat appears.",
                    "regeneration_text": "The archive beat is regenerated from an explicit script variant.",
                },
                {"op": "end"},
            ]
        },
    }
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program=program,
    )
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Scripted generation",
            "primary_character_id": character_id,
            "vn_asset_pack_id": pack_id,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])

    generated = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "generate-intro"},
    )
    assert generated.status_code == 200
    generation_event = next(
        event for event in generated.json()["events"] if event["event_type"] == "model_turn"
    )
    generation_results = generation_event["event_payload"]["generation_results"]
    assert generation_results[0]["id"] == "intro-beat"
    assert generation_results[0]["regenerated"] is False
    assert generation_results[0]["model_invoked"] is False
    assert generation_results[0]["source"] == "script_literal"

    replayed = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "generate-intro"},
    )
    assert replayed.status_code == 200
    assert replayed.json()["replayed"] is True
    assert replayed.json()["events"] == generated.json()["events"]

    regenerated = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/regenerate",
        json={"client_scene_version": 1, "idempotency_key": "regenerate-intro"},
    )
    assert regenerated.status_code == 200
    regenerated_event = next(
        event for event in regenerated.json()["events"] if event["event_type"] == "model_turn"
    )
    assert regenerated_event["event_payload"]["generation_results"][0]["id"] == "intro-beat"
    assert regenerated_event["event_payload"]["generation_results"][0]["regenerated"] is True
    assert regenerated.json()["scene_version"] == 2


def test_scripted_story_generate_without_literal_text_can_pause_for_confirmation(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    program = {
        "schema_version": "vn_script_program.v1",
        "entry_label": "start",
        "primary_asset_pack_id": pack_id,
        "variables": {},
        "labels": {
            "start": [
                {
                    "op": "generate",
                    "id": "intro-beat",
                    "prompt": "Introduce the archive door",
                    "requires_user_confirm": True,
                }
            ]
        },
    }
    published = _publish_script_version(
        chacha_db,
        owner_user_id=42,
        pack_id=pack_id,
        program=program,
    )
    session_response = client.post(
        "/api/v1/vn-play/sessions",
        json={
            "mode": "scripted_story",
            "title": "Scripted generation",
            "primary_character_id": character_id,
            "vn_asset_pack_id": pack_id,
            "script_id": published["script_id"],
            "script_version_id": published["version_id"],
            "acknowledgements": ["character_safety_missing"],
        },
    )
    assert session_response.status_code == 201
    session_id = int(session_response.json()["id"])

    generated = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "generate-intro-no-literal"},
    )

    assert generated.status_code == 200
    payload = generated.json()
    assert payload["script_state"]["position"]["waiting_reason"] == "generation_confirmation"


def test_setup_options_uses_lightweight_character_selector_queries(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )

    def fail_full_character_query(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("setup options should not load full character rows")

    def query_selector_rows(
        self: CharactersRAGDB,
        *,
        query: str | None = None,
        include_deleted: bool = False,
        limit: int = 25,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        return (
            [
                {
                    "id": character_id,
                    "name": "Mira",
                    "description": "A careful archivist.",
                    "tags": ["guide", "archive"],
                    "extensions": {"tldw": {"favorite": True}},
                    "deleted": False,
                    "has_image": True,
                }
            ],
            1,
        )

    def get_selector_row(
        self: CharactersRAGDB,
        selected_character_id: int,
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        assert selected_character_id == character_id
        return {
            "id": character_id,
            "name": "Mira",
            "description": "A careful archivist.",
            "tags": ["guide", "archive"],
            "extensions": {"tldw": {"favorite": True}},
            "deleted": False,
            "has_image": True,
        }

    monkeypatch.setattr(CharactersRAGDB, "query_character_cards", fail_full_character_query)
    monkeypatch.setattr(CharactersRAGDB, "get_character_card_by_id", fail_full_character_query)
    monkeypatch.setattr(
        CharactersRAGDB,
        "query_character_setup_options",
        query_selector_rows,
        raising=False,
    )
    monkeypatch.setattr(
        CharactersRAGDB,
        "get_character_setup_option_by_id",
        get_selector_row,
        raising=False,
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["selected_character"]["has_image"] is True
    assert body["characters"][0]["favorite"] is True


def test_setup_options_description_preview_respects_max_length(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    long_description = " ".join(["archivist"] * 40)
    chacha_db.update_character_card(
        character_id,
        {"description": long_description},
        expected_version=1,
    )

    response = client.get("/api/v1/vn-play/setup-options")

    assert response.status_code == 200
    description_preview = response.json()["characters"][0]["description_preview"]
    assert description_preview.endswith("...")
    assert len(description_preview) <= 160


def test_setup_options_preserves_selected_character_outside_page(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    selected_character_id = _add_character(
        chacha_db,
        name="Zara",
        description="A pilot who knows the archive station.",
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?character_limit=1&character_offset=0&selected_character_id={selected_character_id}"
    )

    assert response.status_code == 200
    body = response.json()
    page_character_ids = {item["id"] for item in body["characters"]}
    assert body["selected_character"]["id"] == selected_character_id
    assert selected_character_id not in page_character_ids
    assert character_id in page_character_ids


def test_setup_options_warns_for_unready_and_incompatible_packs(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    other_character_id = _add_character(chacha_db, name="Zara")
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=other_character_id,
        title="Zara Draft Pack",
        content_rating="mature",
        ready=False,
    )

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?selected_character_id={character_id}&content_rating=general"
    )

    assert response.status_code == 200
    pack = response.json()["asset_packs"][0]
    warning_codes = {warning["code"] for warning in pack["warning_summary"]["warnings"]}
    assert pack["ready"] is False
    assert pack["compatibility"]["status"] == "different_character"
    assert pack["warning_summary"]["requires_acknowledgement"] is True
    assert "pack_character_mismatch" in warning_codes
    assert "pack_not_ready" in warning_codes
    assert "content_rating_mismatch" in warning_codes


def test_setup_options_marks_untrusted_import_provenance(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
) -> None:
    pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )
    repo = VNAssetPacksRepository.initialized(chacha_db)
    preview = repo.create_import_preview(
        owner_user_id=42,
        job_id="preview-job",
        status="completed",
        archive_path="test-artifacts/preview.vnpack",
    )
    repo.create_import_journal(
        owner_user_id=42,
        preview_id=int(preview["id"]),
        job_id="import-job",
        status="completed",
        stage="completed",
        trust_mode="untrusted_import",
        target_mode="create_new",
        target_pack_id=pack_id,
        completed_at="2026-05-09T00:00:00Z",
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    pack = response.json()["asset_packs"][0]
    warning_codes = {warning["code"] for warning in pack["warning_summary"]["warnings"]}
    assert pack["trust_level"] == "untrusted_import"
    assert pack["trust_source"] == "latest_import_journal"
    assert "pack_untrusted_import" in warning_codes


def test_setup_options_degrades_to_unknown_when_provenance_lookup_fails(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )

    def failing_provenance_lookup(
        self: VNAssetPacksRepository,
        *,
        owner_user_id: int,
        pack_ids: list[int],
    ) -> dict[int, dict[str, Any]]:
        raise RuntimeError("journal lookup unavailable")

    monkeypatch.setattr(
        VNAssetPacksRepository,
        "latest_completed_import_provenance_by_pack_ids",
        failing_provenance_lookup,
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    pack = response.json()["asset_packs"][0]
    assert pack["trust_level"] == "unknown"
    assert pack["trust_source"] == "unknown"


def test_setup_options_evaluates_readiness_only_for_returned_pack_page(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
        title="Mira - First Pack",
    )
    second_pack_id = _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
        title="Mira - Second Pack",
    )
    original_get_readiness = VNAssetPackService.get_readiness
    readiness_calls: list[int] = []

    def tracking_get_readiness(
        self: VNAssetPackService,
        pack_id: int,
    ) -> Any:
        readiness_calls.append(pack_id)
        return original_get_readiness(self, pack_id)

    monkeypatch.setattr(VNAssetPackService, "get_readiness", tracking_get_readiness)

    response = client.get(
        "/api/v1/vn-play/setup-options"
        f"?selected_character_id={character_id}&pack_limit=1"
    )

    assert response.status_code == 200
    body = response.json()
    assert [pack["id"] for pack in body["asset_packs"]] == [first_pack_id]
    assert second_pack_id not in readiness_calls
    assert readiness_calls == [first_pack_id]
    assert body["pagination"]["asset_packs"]["has_more"] is True


def test_setup_options_pack_listing_does_not_compute_planned_output_count(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )

    def fail_planned_output_count(self: VNAssetPackService, pack_id: int) -> int:
        raise AssertionError("setup pack listing should not scan slots for planned counts")

    monkeypatch.setattr(
        VNAssetPackService,
        "_planned_output_count",
        fail_planned_output_count,
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    assert response.json()["asset_packs"][0]["title"] == "Mira - Archive Pack"


def test_setup_options_missing_required_assets_warning_uses_structured_errors(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
    )

    def readiness_with_false_positive_text(
        self: VNAssetPackService,
        pack_id: int,
    ) -> VNAssetReadinessResponse:
        return VNAssetReadinessResponse(
            ready=True,
            status="ready",
            warnings=["Required assets are present, none are missing."],
            errors=[],
        )

    monkeypatch.setattr(
        VNAssetPackService,
        "get_readiness",
        readiness_with_false_positive_text,
    )

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    warning_codes = {
        warning["code"]
        for warning in response.json()["asset_packs"][0]["warning_summary"]["warnings"]
    }
    assert "pack_missing_required_assets" not in warning_codes

    def readiness_with_structured_missing_required_slot(
        self: VNAssetPackService,
        pack_id: int,
    ) -> VNAssetReadinessResponse:
        return VNAssetReadinessResponse(
            ready=False,
            status="not_ready",
            warnings=[],
            errors=["required_slot_not_ready:123"],
        )

    monkeypatch.setattr(
        VNAssetPackService,
        "get_readiness",
        readiness_with_structured_missing_required_slot,
    )

    structured_response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert structured_response.status_code == 200
    structured_warning_codes = {
        warning["code"]
        for warning in structured_response.json()["asset_packs"][0]["warning_summary"]["warnings"]
    }
    assert "pack_missing_required_assets" in structured_warning_codes


def test_setup_options_degrades_when_pack_readiness_fails(
    client: TestClient,
    chacha_db: CharactersRAGDB,
    character_id: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_pack(
        chacha_db,
        owner_user_id=42,
        character_id=character_id,
        title="Mira - Fragile Pack",
    )

    def failing_get_readiness(
        self: VNAssetPackService,
        pack_id: int,
    ) -> Any:
        raise RuntimeError("readiness backend unavailable")

    monkeypatch.setattr(VNAssetPackService, "get_readiness", failing_get_readiness)

    response = client.get(
        f"/api/v1/vn-play/setup-options?selected_character_id={character_id}"
    )

    assert response.status_code == 200
    pack = response.json()["asset_packs"][0]
    warning_codes = {warning["code"] for warning in pack["warning_summary"]["warnings"]}
    assert pack["ready"] is False
    assert pack["readiness_status"] == "unknown"
    assert "readiness_unavailable" in warning_codes


def test_setup_options_returns_global_empty_states_for_empty_user(
    client: TestClient,
    chacha_db: CharactersRAGDB,
) -> None:
    characters, _ = chacha_db.query_character_cards(limit=100)
    for character in characters:
        chacha_db.soft_delete_character_card(int(character["id"]), int(character["version"]))

    response = client.get("/api/v1/vn-play/setup-options")

    assert response.status_code == 200
    empty_states = {state["code"]: state for state in response.json()["empty_states"]}
    assert empty_states["no_characters"]["scope"] == "global"
    assert empty_states["no_asset_packs"]["scope"] == "global"


def test_turn_endpoint_rejects_stale_scene_version(
    client: TestClient,
    session_id: int,
) -> None:
    first = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={"input_text": "Hello", "client_scene_version": 0, "idempotency_key": "a"},
    )
    assert first.status_code == 200

    stale = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={"input_text": "Again", "client_scene_version": 0, "idempotency_key": "b"},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "stale_scene_version"

    stale_retry = client.post(
        f"/api/v1/vn-play/sessions/{session_id}/turn",
        json={"input_text": "Again", "client_scene_version": 0, "idempotency_key": "b"},
    )
    assert stale_retry.status_code == 409
    assert stale_retry.json()["detail"]["code"] == "stale_scene_version"


def test_script_generation_confirmation_cancel_and_history_api(
    chacha_db: CharactersRAGDB,
) -> None:
    api_client, service, session_id, adapter = _scripted_generation_api_client(
        chacha_db,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": 10,
            "variables": {},
            "labels": {
                "start": [
                    {
                        "op": "generate",
                        "id": "confirm-me",
                        "prompt": "Write after confirmation",
                        "requires_user_confirm": True,
                    }
                ]
            },
        },
    )
    paused = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "pause-generation"},
    )
    assert paused.status_code == 200
    waiting = paused.json()["script_state"]["waiting_generation_confirmation"]
    assert waiting["generation_point_key"] == "start:0:confirm-me"
    assert adapter.calls == []

    canceled = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generation-requests/"
        f"{waiting['generation_request_id']}/cancel",
        json={"client_scene_version": 1, "idempotency_key": "cancel-generation"},
    )
    assert canceled.status_code == 200
    assert canceled.json()["script_state"]["position"]["waiting_reason"] == "generation_canceled"

    replayed = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generation-requests/"
        f"{waiting['generation_request_id']}/cancel",
        json={"client_scene_version": 1, "idempotency_key": "cancel-generation"},
    )
    assert replayed.status_code == 200
    assert replayed.json()["replayed"] is True

    stale = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generation-requests/"
        f"{waiting['generation_request_id']}/cancel",
        json={"client_scene_version": 0, "idempotency_key": "cancel-generation-stale"},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "stale_scene_version"

    history = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations?limit=10&offset=0"
    )
    assert history.status_code == 200
    body = history.json()
    assert body["pagination"]["mode"] == "offset"
    assert body["limit"] == body["pagination"]["limit"] == 10
    assert body["offset"] == body["pagination"]["offset"] == 0
    assert body["total"] == 0
    assert "raw_output_debug" not in json.dumps(body)
    assert "Write after confirmation" not in json.dumps(body)

    generation = service.repo.get_generation_by_point(
        session_id=session_id,
        owner_user_id=42,
        generation_point_key="start:0:confirm-me",
    )
    assert generation is not None


def test_script_generation_confirm_regenerate_activate_and_debug_api_redaction(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _ScriptedGenerationAdapter(
        raw_content='{"schema":"choice_set","choices":[{"id":"first","text":"First choice"}]}'
    )
    api_client, service, session_id, adapter = _scripted_generation_api_client(
        chacha_db,
        adapter=adapter,
        program={
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": 10,
            "variables": {},
            "labels": {
                "start": [
                    {
                        "op": "generate",
                        "id": "choice",
                        "prompt": "Choice",
                        "requires_user_confirm": True,
                        "output_schema": "choice_set",
                        "on_generated_choice": "after",
                    }
                ],
                "after": [{"op": "end"}],
            },
        },
    )
    paused = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/advance",
        json={"client_scene_version": 0, "idempotency_key": "confirm-pause"},
    )
    assert paused.status_code == 200
    request_id = paused.json()["script_state"]["waiting_generation_confirmation"][
        "generation_request_id"
    ]

    confirmed = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generation-requests/{request_id}/confirm",
        json={"client_scene_version": 1, "idempotency_key": "confirm-execute"},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["script_state"]["waiting_choice"]["choices"][0]["id"] == "first"
    assert len(adapter.calls) == 1
    generation_id = confirmed.json()["script_state"]["active_generation"]["generation_id"]
    first_revision_id = confirmed.json()["script_state"]["active_generation"]["revision_id"]

    stale_regenerate = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/regenerate",
        json={"client_scene_version": 1, "idempotency_key": "stale-regenerate-choice"},
    )
    assert stale_regenerate.status_code == 409
    assert stale_regenerate.json()["detail"]["code"] == "stale_scene_version"

    adapter.raw_content = (
        '{"schema":"choice_set","choices":[{"id":"second","text":"Second choice"}]}'
    )
    regenerated = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/regenerate",
        json={"client_scene_version": 2, "idempotency_key": "regenerate-choice"},
    )
    assert regenerated.status_code == 200
    assert regenerated.json()["script_state"]["waiting_choice"]["choices"][0]["id"] == "second"
    second_revision_id = regenerated.json()["script_state"]["active_generation"]["revision_id"]
    assert second_revision_id != first_revision_id

    activated = api_client.post(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{first_revision_id}/activate",
        json={"client_scene_version": 3, "idempotency_key": "activate-first"},
    )
    assert activated.status_code == 200
    assert activated.json()["script_state"]["waiting_choice"]["choices"][0]["id"] == "first"

    history = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations?limit=1&offset=0"
    )
    assert history.status_code == 200
    history_body = history.json()
    assert history_body["total"] == 2
    assert history_body["has_more"] is True
    assert history_body["next_offset"] == 1
    assert history_body["items"][0]["id"] == second_revision_id
    assert "raw_output_debug" not in json.dumps(history_body)

    second_revision = service.repo.get_generation_revision(second_revision_id, owner_user_id=42)
    assert second_revision is not None
    service.repo.update_generation_revision_diagnostics(
        second_revision_id,
        raw_output_debug={"raw": "blocked raw text"},
        parser_diagnostics={"trace": "parser detail"},
        moderation_diagnostics={"blocked": True},
        owner_user_id=42,
    )

    debug_redacted = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{second_revision_id}/debug"
    )
    assert debug_redacted.status_code == 200
    assert debug_redacted.json()["raw_output_debug_state"] == "available"
    assert debug_redacted.json()["raw_output_debug"]["raw"] == "blocked raw text"

    revision_list = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        "revisions?limit=10&offset=0"
    )
    assert revision_list.status_code == 200
    assert revision_list.json()["total"] == 2
    revision_detail = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{second_revision_id}"
    )
    assert revision_detail.status_code == 200
    assert "raw_output_debug" not in json.dumps(revision_detail.json())

    blocked_revision = service.repo.create_generation_revision(
        session_id=session_id,
        owner_user_id=42,
        generation_id=generation_id,
        generation_request_id=int(second_revision["generation_request_id"]),
        status="moderation_blocked",
        output_schema="choice_set",
        raw_output_debug={"raw_model_output": "moderation blocked raw text"},
        moderation_diagnostics={"policy": "test", "raw_text": "sensitive moderation text"},
        source="model",
    )
    blocked_revision_id = int(blocked_revision["id"])
    blocked_default = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{blocked_revision_id}/debug"
    )
    assert blocked_default.status_code == 200
    assert blocked_default.json()["raw_output_debug_state"] == "redacted"
    assert "moderation blocked raw text" not in json.dumps(blocked_default.json())
    assert blocked_default.json()["moderation_diagnostics"]["raw_text"]["redacted"] is True

    debug_revealed = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{blocked_revision_id}/debug"
        "?include_blocked_raw=true&confirm=REVEAL_MODERATION_BLOCKED"
    )
    assert debug_revealed.status_code == 200
    assert debug_revealed.json()["raw_output_debug_state"] == "revealed"
    assert (
        debug_revealed.json()["raw_output_debug"]["raw_model_output"]
        == "moderation blocked raw text"
    )

    async def override_intruder() -> User:
        return User(id=99, username="user-99")

    async def override_intruder_principal() -> AuthPrincipal:
        return AuthPrincipal(kind="user", user_id=99, username="user-99")

    api_client.app.dependency_overrides[get_request_user] = override_intruder
    api_client.app.dependency_overrides[get_auth_principal] = override_intruder_principal
    forbidden = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{second_revision_id}/debug?owner_user_id=42"
    )
    assert forbidden.status_code == 403
    assert forbidden.json()["detail"]["code"] == "debug_read_forbidden"

    async def test_owner_db(user_id: int) -> CharactersRAGDB:
        assert user_id == 42
        return chacha_db

    async def override_debug_reader() -> AuthPrincipal:
        return AuthPrincipal(
            kind="user",
            user_id=99,
            username="user-99",
            permissions=["vn_play.debug.read"],
        )

    async def override_raw_debug_reader() -> AuthPrincipal:
        return AuthPrincipal(
            kind="user",
            user_id=99,
            username="user-99",
            permissions=["vn_play.debug.read_raw"],
        )

    monkeypatch.setattr("tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps.get_chacha_db_for_user_id", test_owner_db)
    api_client.app.dependency_overrides[get_auth_principal] = override_debug_reader
    raw_forbidden = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{blocked_revision_id}/debug?owner_user_id=42"
        "&include_blocked_raw=true&confirm=REVEAL_MODERATION_BLOCKED"
    )
    assert raw_forbidden.status_code == 403
    assert raw_forbidden.json()["detail"]["code"] == "debug_raw_read_forbidden"

    api_client.app.dependency_overrides[get_auth_principal] = override_raw_debug_reader
    raw_allowed = api_client.get(
        f"/api/v1/vn-play/sessions/{session_id}/script/generations/{generation_id}/"
        f"revisions/{blocked_revision_id}/debug?owner_user_id=42"
        "&include_blocked_raw=true&confirm=REVEAL_MODERATION_BLOCKED"
    )
    assert raw_allowed.status_code == 200
    assert raw_allowed.json()["raw_output_debug_state"] == "revealed"


def test_delete_session_endpoint_soft_deletes(
    client: TestClient,
    session_id: int,
) -> None:
    response = client.delete(f"/api/v1/vn-play/sessions/{session_id}")

    assert response.status_code == 204
    assert client.get(f"/api/v1/vn-play/sessions/{session_id}").status_code == 404


@pytest.mark.parametrize("points", [1, 100])
def test_vn_history_pages_fetch_only_displayed_revisions(chacha_db, monkeypatch, points):
    """History must bound both generation and profile reads, even for many points."""
    from tldw_Server_API.app.core.DB_Management import VNPlay_DB

    client, service, sid, _ = _scripted_generation_api_client(chacha_db, program={})
    repo = service.repo
    revisions = []
    for owner in (42, 43):
        session = (
            sid
            if owner == 42
            else repo.create_session(
                owner_user_id=owner,
                mode=MODE_SCRIPTED_STORY,
                title="Other",
                primary_character_id=2,
                vn_asset_pack_id=10,
            )["id"]
        )
        for point in range(points if owner == 42 else 1):
            profile = _generation_profile_snapshot(chacha_db)
            ids = {"session_id": session, "owner_user_id": owner}
            generation = repo.get_or_create_generation(
                **ids,
                generation_point_key=f"point-{point}",
                output_schema="narrative_dialogue",
                generation_profile_key=f"profile-{point}",
                generation_profile_snapshot_id=profile["id"],
            )
            for n in range(23 if point == 0 and owner == 42 else 1):
                request = repo.create_generation_request(
                    **ids, generation_id=generation["id"], request_kind="automatic", client_scene_version=0
                )
                revision = repo.create_generation_revision(
                    **ids,
                    generation_id=generation["id"],
                    generation_request_id=request["id"],
                    status="completed",
                    output_schema="narrative_dialogue",
                    public_output={"value": n},
                    raw_output_debug={"private": "hidden"},
                )
                if owner == 42:
                    revisions.append((revision["id"], generation["id"], profile["id"]))
    root = f"/api/v1/vn-play/sessions/{sid}/script/generations"
    assert client.get(f"{root}/{generation['id']}/revisions").status_code == 404
    assert client.get(f"/api/v1/vn-play/sessions/{session}/script/generations").status_code == 404
    queries, decoded = [], []
    execute, decode = chacha_db.execute_query, VNPlay_DB._decode_generation_revision

    def observe_query(sql, *args, **kwargs):
        if any(table in sql.lower() for table in ("vn_play_generation", "vn_profile_snapshots")):
            queries.append(sql)
        return execute(sql, *args, **kwargs)

    def observe_decode(row):
        decoded.append(row["id"])
        return decode(row)

    monkeypatch.setattr(chacha_db, "execute_query", observe_query)
    monkeypatch.setattr(VNPlay_DB, "_decode_generation_revision", observe_decode)
    for url, rows in [(root, revisions), (f"{root}/{revisions[0][1]}/revisions", revisions[:23])]:
        for offset in (1, len(rows) - 2, len(rows), 10**24):
            queries.clear()
            decoded.clear()
            response = client.get(url, params={"limit": 20, "offset": offset})
            assert response.status_code == 200, response.text
            body = response.json()
            expected = rows[::-1][offset : offset + 20]
            assert [
                (item["id"], item["generation_id"], item["profile"]["snapshot_id"]) for item in body["items"]
            ] == expected
            assert "hidden" not in response.text
            assert all(item["profile"]["moderation_required"] is False for item in body["items"])
            assert body["total"] == len(rows)
            assert body["has_more"] is (offset + 20 < len(rows))
            assert body["next_offset"] == (offset + 20 if offset + 20 < len(rows) else None)
            for key in ("total", "offset", "limit", "has_more", "next_offset"):
                assert body[key] == body["pagination"][key]
            assert decoded == [r[0] for r in expected]
            assert len(queries) <= 4
