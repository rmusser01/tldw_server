"""Loopback fixture for buddy-emotes.spec.ts. Uses isolated SQLite and synthetic identity, provider and artwork."""

import base64
import json
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import uvicorn
from fastapi import APIRouter, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import character_chat_sessions as sessions
from tldw_Server_API.app.api.v1.endpoints import character_messages, chat, native_forks
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import create_character_conversation
from tldw_Server_API.app.core.Character_Chat.roleplay_resume_contract import (
    ROLEPLAY_RESUME_CONTRACT_VERSION,
    ROLEPLAY_RESUME_FEATURES,
)
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def create_fixture(root: Path) -> FastAPI:
    """Use one disposable owner and a fresh attached conversation per browser."""
    # A path alone can still select the configured shared PostgreSQL store.
    path = str(root / "chacha.db")
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
    db = CharactersRAGDB(db_path=path, client_id="1", owner_user_id="1", backend=backend)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            db.close_all_connections()

    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI(openapi_url=None, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"(http://(localhost|127\.0\.0\.1):\d+|chrome-extension://[a-z]+)",
        allow_methods=["*"],
        allow_headers=["*"],
        allow_credentials=True,
        expose_headers=["Idempotency-Replayed"],
    )
    app.dependency_overrides[get_chacha_db_for_user] = lambda: db
    app.dependency_overrides[get_request_user] = lambda: user
    app.include_router(native_forks.router, prefix="/api/v1")
    # Preserve the production request validators, response models and dependencies.
    for module, prefix, endpoints in (
        (chat, "/api/v1/chat", {chat.capture_conversation_history}),
        (
            character_messages,
            "/api/v1",
            {
                character_messages.get_chat_messages,
                character_messages.edit_message,
                character_messages.get_message,
                character_messages.append_roleplay_resume_input,
            },
        ),
        (
            sessions,
            "/api/v1/chats",
            {
                sessions.get_chat_session,
                sessions.get_chat_settings,
                sessions.character_chat_completion,
            },
        ),
    ):
        routes = [route for route in module.router.routes if getattr(route, "endpoint", None) in endpoints]
        if len(routes) != len(endpoints):
            raise RuntimeError(f"Missing production route in {prefix}")
        app.include_router(APIRouter(routes=routes), prefix=prefix)
    actor = {"name": "River", "description": "Test character", "first_message": "Hello!"}
    actor = {**actor, "id": db.add_character_card(actor)}
    states = ["idle", "happy", "sad-smile"]
    buddy = {
        "id": "duck",
        "name": "Duck",
        "display_mode": "dynamic",
        "version": 1,
        "manifest": {
            "manifest_version": 1,
            "renderer_type": "sprite_frames",
            "states": {key: {"animation_id": key} for key in states},
            "animations": {key: {"asset_ids": [key]} for key in states},
        },
        "assets": [
            {"id": key, "content_url": f"/api/v1/buddies/duck/assets/{key}/content", "mime_type": "image/png"}
            for key in states
        ],
    }
    conversation = {}

    @app.post("/fixture/prepare")
    def prepare() -> dict:
        """Seed the next serial scenario. The runtime always reads the saved chat by ID."""
        cid = create_character_conversation(
            db,
            conversation_data={"title": "River chat", "character_id": actor["id"]},
            provider="local-llm",
            model="local-test",
        )
        conversation.update(
            id=cid,
            title="River chat",
            assistant_kind="character",
            assistant_id=str(actor["id"]),
            character_id=actor["id"],
            scope_type="global",
            workspace_id=None,
        )
        return conversation

    @app.get("/fixture/fork/{source}")
    def committed_fork(source: str):
        """Observe the committed request independently of the browser or its transport."""
        with db.transaction() as conn:
            row = conn.execute(
                "SELECT canonical_request_json, result_json FROM native_chat_operations "
                "WHERE source_conversation_id = ? AND operation_kind = 'native_fork_v1' AND state = 'committed'",
                (source,),
            ).fetchone()
        if row is None:
            return None
        return {
            "fidelity": json.loads(row["canonical_request_json"])["fidelity"],
            "receipt": json.loads(row["result_json"]),
        }

    @app.get("/api/v1/buddies/duck/assets/{state}/content")
    def image(state: str):
        return Response(TINY_PNG, media_type="image/png")

    @app.get("/{path:path}")
    def read(path: str, request: Request):
        route = "/" + path.removeprefix("api/v1/")
        if route == "/visual-identities/bindings/resolve":
            key = request.query_params.get("expression_key", "neutral")
            return {
                "actor_kind": "character",
                "actor_id": str(actor["id"]),
                "pack_id": 1,
                "pack_version_id": 2,
                "requested_expression_key": key,
                "expression_key": key,
                "asset_id": 1,
                "fallback_reason": "requested",
                "is_animated": False,
                "content_type": "image/png",
                "asset_url": f"{request.base_url}api/v1/buddies/duck/assets/{key}/content",
            }
        return {
            "/health": {"status": "ok", "healthy": True},
            "/openapi.json": {
                "openapi": "3.0.0",
                "info": {"version": "fixture"},
                "paths": {"/api/v1/chat/completions": {}},
            },
            "/config/quickstart": {"auth_mode": "single_user", "setup_required": False},
            "/config/docs-info": {
                "capabilities": {
                    "persona": True,
                    "roleplay_resume_contract_version": ROLEPLAY_RESUME_CONTRACT_VERSION,
                    "roleplay_resume_features": list(ROLEPLAY_RESUME_FEATURES),
                },
                "supported_features": {"persona": True},
            },
            "/users/me/profile": {"id": 1, "username": "tester", "preferences": {}},
            "/llm/models": ["h1-model"],
            "/llm/models/metadata": [
                {"id": "h1-model", "name": "H1 Model", "provider": "openai", "capabilities": ["chat"]}
            ],
            "/llm/providers": [{"id": "openai", "configured": True, "available": True}],
            "/characters/": [actor],
            f"/characters/{actor['id']}": actor,
            "/buddies": {"buddies": [buddy]},
            "/buddies/duck": buddy,
            "/buddies/attachment": {
                "version": 1,
                "client_slot": "default",
                "attachment": {
                    "buddy_id": "duck",
                    "scope_type": "conversation",
                    "scope_id": conversation.get("id", "pending"),
                },
            },
            "/buddies/attachment/conversations": {"conversations": [conversation] if conversation else []},
            "/buddies/attachment/activity": {"items": []},
            "/buddies/turns": {"turns": []},
        }.get(route, [])

    return app


if __name__ == "__main__":
    runtime = create_autospec(sessions.ProviderCredentialRuntime, instance=True)
    runtime.resolve.return_value = SimpleNamespace(api_key=None, app_config={}, credentials_resolved=True)
    with (
        tempfile.TemporaryDirectory() as directory,
        patch.object(sessions, "_new_character_credential_runtime", return_value=runtime),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
            return_value="Emote: happy\nHello 😀\nEmote: sad smile\nAnswer",
        ),
    ):
        uvicorn.run(create_fixture(Path(directory)), host="127.0.0.1", port=18450)
