"""Loopback fixture for buddy-emotes.spec.ts. Uses isolated SQLite and synthetic identity, provider and artwork."""

import asyncio
import base64
import hashlib
import json
import os
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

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
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.LLM_Calls.sse import sse_data, sse_done
from tldw_Server_API.app.core.Provider_Credentials import provider_credential_runtime
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ResolvedByokCredentials
from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
    LLMProviderOverride,
    set_llm_provider_overrides_cache_for_tests,
)

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def create_fixture(root: Path) -> FastAPI:
    """Use one disposable owner and a fresh attached conversation per browser."""
    # A path alone can still select the configured shared PostgreSQL store.
    path = str(root / "chacha.db")
    backend = SQLiteBackend(DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=path))
    db = CharactersRAGDB(db_path=path, client_id="1", owner_user_id="1", backend=backend)

    calls = []

    async def native_provider(**kwargs) -> AsyncIterator[str]:
        content = kwargs["messages_payload"][-1]["content"]
        prompt = content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
        calls.append({"model": kwargs["model"], "tools": kwargs.get("tools", []), "prompt": prompt})
        yield sse_data({"choices": [{"index": 0, "delta": {"content": "Emote: sad smile\nAnswer"}}]})
        if prompt == "Tool stale":
            await asyncio.sleep(2)
        decorate = prompt not in ("Tool none", "Tool unsupported")
        if decorate:
            for index in range(2 if prompt == "Tool duplicate" else 1):
                call = {"index": index, "type": "function", "id": "call_happy",
                        "function": {"name": "set_visual_state", "arguments": '{"state":'}}
                yield sse_data({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]})
                fragment = {"index": index, "function": {"arguments": '"happy"}'}}
                yield sse_data({"choices": [{"index": 0, "delta": {"tool_calls": [fragment]}}]})
        finish = "tool_calls" if decorate else "stop"
        yield sse_data({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        yield sse_done()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        set_llm_provider_overrides_cache_for_tests({
            "openai": LLMProviderOverride(provider="openai", api_key="fixture"),
        })
        try:
            with (
                patch.dict(os.environ, {"TLDW_VISUAL_STATE_TOOL_ENABLED": "true", "MODERATION_STREAM_BUFFER_CHARS": "0"}),
                patch("tldw_Server_API.app.core.LLM_Calls.gateway.perform_chat_api_call", native_provider),
            ):
                yield
        finally:
            set_llm_provider_overrides_cache_for_tests({})
            db.close_all_connections()

    user = User(id=1, username="tester", email="t@example.com", is_active=True, roles=["user"])
    app = FastAPI(openapi_url=None, lifespan=lifespan)
    app.add_middleware(ChaChaOperationMiddleware)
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
        (chat, "/api/v1/chat", {chat.capture_conversation_history, chat.create_chat_completion}),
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
        routes = [route for route in module.router.routes if getattr(route, "endpoint", None) in endpoints
                  and "/completions/media/" not in route.path]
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

    @app.get("/fixture/provider-records")
    def provider_records() -> dict:
        return {"calls": calls}

    @app.post("/fixture/prepare")
    def prepare(shell: bool = False) -> dict:
        """Seed the next serial scenario. The runtime always reads the saved chat by ID."""
        app.state.shell = shell
        calls.clear()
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

    # Synthetic reviewed pack. Production rendering still uses authenticated asset reads.
    profile = {
        "id": "owl",
        "name": "Owl",
        "buddy_summary": {
            "has_buddy": True,
            "persona_name": "Owl",
            "visual": {"species_id": "owl", "silhouette_id": "perch", "palette_id": "dawn"},
        },
    }
    pack_path = "/api/v1/persona/profiles/owl/visual-packs"
    pack = {
        "persona_id": "owl",
        "user_id": "1",
        "id": "pack",
        "title": "Owl reactions",
        "renderer_type": "sprite_frames",
        "manifest_version": 1,
        "version": 3,
        "revision_number": 1,
        "status": "active",
        "review": {"pack_id": "pack", "user_id": "1", "pack_version": 1, "fingerprint": "f" * 64},
        "manifest": buddy["manifest"],
        "assets": [
            {
                "id": key,
                "pack_id": "pack",
                "persona_id": "owl",
                "url": f"{pack_path}/pack/assets/{key}/content",
                "mime_type": "image/png",
                "asset_role": "frame",
                "byte_size": len(TINY_PNG),
                "checksum_sha256": hashlib.sha256(TINY_PNG).hexdigest(),
                "width": 1,
                "height": 1,
            }
            for key in states
        ],
    }
    app.get(pack_path + "/pack/assets/{state}/content")(image)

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
            "/persona/catalog": [profile],
            "/persona/profiles/owl": profile,
            "/persona/profiles/owl/visual-packs": [pack],
            "/persona/profiles/owl/visual-packs/pack": pack,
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
            "/llm/models": ["h1-model", "gpt-4o-mini"],
            "/llm/models/metadata": [
                {"id": "gpt-4o-mini", "name": "GPT-4o Mini", "provider": "openai", "capabilities": ["chat", "tools"]},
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
                "attachment": None if getattr(app.state, "shell", False) else {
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


async def _fixture_credentials(provider: str, **_kwargs: object) -> ResolvedByokCredentials:
    """Keep credential handles request-owned while the loopback fixture stays offline."""
    return ResolvedByokCredentials(
        provider=provider, api_key=None, app_config={}, credential_fields={}, source="server", allowlisted=True,
    )


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as directory,
        patch.object(provider_credential_runtime, "load_server_config_snapshot", return_value={}),
        patch.object(provider_credential_runtime, "resolve_byok_credentials", _fixture_credentials),
        patch(
            "tldw_Server_API.app.core.Chat.chat_service.perform_chat_api_call",
            return_value="Emote: happy\nHello 😀\nEmote: sad smile\nAnswer",
        ),
    ):
        uvicorn.run(create_fixture(Path(directory)), host="127.0.0.1", port=18450)
