"""TASK-13950.222/.221: synchronous embedding callers run off the event loop and through the embeddings runtime.

Persona exemplars embed in a worker thread (each async frame hands its work to ``asyncio.to_thread``), and every
synchronous caller reaches ``provider_runtime.create_embeddings_batch_async`` through the shared loop thread. Nothing
here reaches a provider: the runtime function, an adapter or the engine is stubbed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from loguru import logger

from tldw_Server_API.app.core.Character_Chat.modules import persona_exemplar_embeddings as persona
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIED_MODEL,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
)

pytestmark = pytest.mark.unit

THREAD = "embeddings-sync-loop"
HF_ID = f"huggingface:{DENIED_MODEL}"
HF_CONFIG = {
    "embedding_config": {
        "default_model_id": HF_ID,
        "models": {HF_ID: {"provider": "huggingface", "model_name_or_path": DENIED_MODEL}},
    }
}
OPENAI_ID = "openai:text-embedding-3-small"
OPENAI_SPEC = {"provider": "openai", "model_name_or_path": "text-embedding-3-small"}
OPENAI_CONFIG = {"embedding_config": {"default_model_id": OPENAI_ID, "models": {OPENAI_ID: OPENAI_SPEC}}}
CANDIDATES = [{"id": "e1", "text": "Stay calm and answer directly."}]


class _Index:
    """A persona vector index with no stored rows: scoring falls through to the embedding function."""

    def __init__(self, **_kwargs: Any) -> None:
        self.stored: list[dict[str, Any]] = []

    def vector_search(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    def store_in_chroma(self, **kwargs: Any) -> None:
        self.stored.append(kwargs)

    def delete_from_collection(self, **_kwargs: Any) -> None:
        return None


@pytest.fixture
def warnings_log():
    records: list[str] = []
    handler = logger.add(lambda message: records.append(message.record["message"]), level="WARNING")
    yield records
    logger.remove(handler)


# ---- the five persona frames embed off the event loop (design point 7) --------------------------------


@pytest.fixture
def embedding_threads(monkeypatch) -> list[bool]:
    """A spy for the persona embedding function: whether its thread had a running event loop."""
    on_loop: list[bool] = []

    def spy(texts, _config, _model_id_override=None):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop.append(False)
        else:
            on_loop.append(True)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(persona, "_load_embedding_helpers", lambda: (spy, lambda: HF_CONFIG))
    monkeypatch.setattr(persona, "_load_chroma_manager_class", lambda: _Index)
    return on_loop


@pytest.fixture
def chacha(tmp_path):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

    db = CharactersRAGDB(tmp_path / "chacha.sqlite", "7")
    character_id = db.add_character_card(
        {"name": "Persona", "description": "d", "personality": "calm", "first_message": "Hello"}
    )
    exemplar = db.add_character_exemplar(
        character_id,
        {"text": "Stay calm and answer directly.", "emotion": "neutral", "scenario": "press_challenge"},
    )
    yield db, character_id, exemplar["id"]
    db.close_connection()


async def _create(db, character_id, _exemplar_id):
    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as ce
    from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarIn

    await ce.create_character_exemplars_endpoint(
        character_id=character_id, exemplar_payload=CharacterExemplarIn(text="Keep it short."), db=db
    )


async def _update(db, character_id, exemplar_id):
    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as ce
    from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarUpdate

    await ce.update_character_exemplar_endpoint(
        update_data=CharacterExemplarUpdate(text="Stay calm, answer directly."),
        character_id=character_id,
        exemplar_id=exemplar_id,
        db=db,
    )


async def _search(db, character_id, _exemplar_id):
    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as ce
    from tldw_Server_API.app.api.v1.schemas.character_schemas import CharacterExemplarSearchRequest

    await ce.search_character_exemplars_endpoint(
        search_request=CharacterExemplarSearchRequest(query="calm", use_embedding_scores=True),
        character_id=character_id,
        db=db,
    )


async def _debug(db, character_id, _exemplar_id):
    from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as ce
    from tldw_Server_API.app.api.v1.schemas.character_schemas import (
        CharacterExemplarSelectionConfig,
        CharacterExemplarSelectionDebugRequest,
    )

    await ce.select_character_exemplars_debug_endpoint(
        request=CharacterExemplarSelectionDebugRequest(
            user_turn="Answer the press calmly.",
            selection_config=CharacterExemplarSelectionConfig(use_embedding_scores=True),
        ),
        character_id=character_id,
        db=db,
    )


async def _chat(db, character_id, _exemplar_id):
    from tldw_Server_API.app.core.Chat import completion_preparation

    state = SimpleNamespace(
        request_data=SimpleNamespace(
            messages=[{"role": "user", "content": "Answer the press calmly."}],
            persona_exemplar_strategy="embeddings",
            persona_exemplar_budget_tokens=None,
        ),
        persona_debug_requested=False,
        persona_debug_meta=None,
        assistant_context=None,
        character_db_id_for_context=character_id,
        native_history_selection=None,
        chat_db=db,
        user_id="7",
        final_system_message="",
        user_base_dir=None,
        current_user=None,
        should_persist=False,
        final_conversation_id=None,
    )
    deps = SimpleNamespace(
        _resolve_effective_persona_budget_tokens=lambda **_kwargs: (400, False, None),
        _PERSONA_EXEMPLAR_DEFAULT_BUDGET=400,
    )
    await completion_preparation._apply_chat_persona_guidance(state, deps)


@pytest.mark.parametrize(
    "frame", [_create, _update, _search, _debug, _chat], ids=["create", "update", "search", "debug", "chat"]
)
def test_persona_exemplar_frames_embed_off_the_event_loop(frame, chacha, embedding_threads):
    asyncio.run(frame(*chacha))

    assert embedding_threads, "the frame never reached the persona embedding function"
    assert embedding_threads == [False] * len(embedding_threads)
