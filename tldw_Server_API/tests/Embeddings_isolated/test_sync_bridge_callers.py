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

# Imported here, before any test patches the runtime: the segmenter binds create_embeddings_batch_async by name, so a
# first import under record_runtime_calls would keep the stub for the rest of the session.
from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Transcript_TreeSegmentation import TreeSegmenter
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    DENIED_MODEL,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
    provider_503,
    record_runtime_calls,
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
        selected_durable=False,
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


# ---- persona reaches the batch function through the bridge ------------------------------------------


def test_persona_reaches_the_batch_function(monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    index = _Index()
    stored = persona.upsert_character_exemplar_embeddings(
        "7", 3, CANDIDATES, chroma_manager=index, embedding_config=HF_CONFIG
    )
    scores = persona.score_exemplars_with_embeddings("calm", CANDIDATES, embedding_config=HF_CONFIG)

    assert stored == 1 and index.stored and set(scores) == {"e1"}
    assert [(c["texts"], c["provider"], c["model_id"], c["thread"]) for c in runtime_calls] == [
        (["Stay calm and answer directly."], "huggingface", HF_ID, THREAD),
        (["calm", "Stay calm and answer directly."], "huggingface", HF_ID, THREAD),
    ]


def test_persona_unconfigured_model_override_never_embeds(monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    # The debug route passes the request's embedding_model_id as the override.
    scores = persona.score_exemplars_with_embeddings(
        "calm", CANDIDATES, model_id_override="huggingface:org/not-configured", embedding_config=HF_CONFIG
    )

    assert scores == {}
    assert runtime_calls == []


def test_persona_degrades_on_a_provider_503_as_before(monkeypatch, warnings_log):
    provider_503(monkeypatch)

    assert persona.upsert_character_exemplar_embeddings("7", 3, CANDIDATES, chroma_manager=_Index(), embedding_config=HF_CONFIG) == 0
    assert persona.score_exemplars_with_embeddings("calm", CANDIDATES, embedding_config=HF_CONFIG) == {}
    assert warnings_log and not [m for m in warnings_log if any(code in m for code in DENIAL_CASES)]


# ---- no caller sends a URL with openai (the per-caller pin; L1's guard is the runtime pin) -----------


def _chroma(tmp_path, config):
    from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

    return ChromaDBManager(
        "7", {"USER_DB_BASE_DIR": str(tmp_path), **config, "chroma_client_settings": {"backend": "stub"}}
    )


def _openai_chroma(tmp_path, _monkeypatch):
    manager = _chroma(tmp_path, OPENAI_CONFIG)
    manager.vector_search("calm", collection_name="no_url", k=1)


def _openai_persona(_tmp_path, _monkeypatch):
    persona.score_exemplars_with_embeddings("calm", CANDIDATES, embedding_config=OPENAI_CONFIG)


def _openai_claims(tmp_path, monkeypatch):
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.Claims_Extraction import claim_vector_reconciliation as repair
    from tldw_Server_API.app.core.DB_Management.media_db.api import managed_media_database
    from tldw_Server_API.tests.DB_Management.test_claim_cluster_rebuild_snapshot import seed

    monkeypatch.setitem(config.settings, "CLAIMS_EMBED", True)
    monkeypatch.setitem(config.settings, "EMBEDDING_CONFIG", OPENAI_CONFIG["embedding_config"])
    monkeypatch.setitem(config.settings, "USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    with managed_media_database(client_id="42", db_path=str(tmp_path / "42" / "Media_DB_v2.db")) as db:
        _media, cid = seed(db, text="original")
        uuid = db.get_claim_with_media(cid)["uuid"]
        db.update_claim(cid, claim_text="changed", reconcile_vectors=True)
        repair.reconcile_claim(db, "42", uuid)


def _openai_retrieval_tuning(_tmp_path, _monkeypatch):
    from tldw_Server_API.app.core.Evaluations.recipes.rag_retrieval_indexes import CandidateIndex

    index = CandidateIndex.__new__(CandidateIndex)
    index.embedding_config = OPENAI_CONFIG
    index._embed(["calm"])


def _openai_agentic(_tmp_path, _monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.agentic_execution import AgenticToolbox

    # A spec URL for openai must never reach the call: the runtime pairs it with the server's key otherwise.
    config = {
        "embedding_config": {
            "default_model_id": OPENAI_ID,
            "models": {OPENAI_ID: {**OPENAI_SPEC, "api_url": "https://openai.example/v1"}},
        }
    }
    cfg = SimpleNamespace(
        enable_section_index=False, enable_semantic_within=False, agentic_provider_embedding_model_id=OPENAI_ID
    )
    AgenticToolbox([], cfg, embedding_app_config=config)._embed(["calm"])


def _openai_tree_segmenter(_tmp_path, _monkeypatch):
    TreeSegmenter(
        configs={"EMBEDDINGS_PROVIDER": "openai", "EMBEDDINGS_MODEL": "text-embedding-3-small"},
        entries=[{"composite": "calm", "speaker": "A"}],
    )


def _openai_mediawiki(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki

    monkeypatch.setattr(Media_Wiki, "settings", {"USER_DB_BASE_DIR": str(tmp_path), "SINGLE_USER_FIXED_ID": 1})
    ok, message = Media_Wiki._store_mediawiki_chunks_in_vector_db(
        chunks=[{"text": "calm"}],
        media_id=1,
        title="Page",
        wiki_name="wiki",
        page_id=1,
        revision_id=1,
        api_name_vector_db=OPENAI_ID,
        api_key_vector_db="request-key",
        chroma_manager=_Index(),
    )
    assert ok, message


@pytest.mark.parametrize(
    "caller",
    [
        _openai_chroma,
        _openai_persona,
        _openai_claims,
        _openai_retrieval_tuning,
        _openai_agentic,
        _openai_tree_segmenter,
        _openai_mediawiki,
    ],
    ids=["chroma", "persona", "claims", "retrieval_tuning", "agentic", "tree_segmenter", "mediawiki"],
)
def test_sync_callers_send_no_url_with_openai(caller, tmp_path, monkeypatch):
    runtime_calls = record_runtime_calls(monkeypatch)
    caller(tmp_path, monkeypatch)

    assert runtime_calls, "the caller never reached the batch function"
    assert [(c["provider"], c["api_url"]) for c in runtime_calls] == [("openai", None)] * len(runtime_calls)


# ---- persona refuses quietly, with the code in its WARNING (R15) --------------------------------------


@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run")
def test_persona_scoring_and_upsert_refuse_quietly_with_the_code(case, warnings_log):
    deny(case)

    assert persona.upsert_character_exemplar_embeddings("7", 3, CANDIDATES, chroma_manager=_Index(), embedding_config=HF_CONFIG) == 0
    assert persona.score_exemplars_with_embeddings("calm", CANDIDATES, embedding_config=HF_CONFIG) == {}
    assert len([m for m in warnings_log if case in m]) == 2, warnings_log


@pytest.mark.usefixtures("engine_must_not_run")
def test_persona_request_refusal_warns_with_the_runtime_code(warnings_log):
    # A configured model whose provider the runtime does not know: refused with a 400 before any provider call.
    unknown = {"embedding_config": {"default_model_id": "voyage-x:m", "models": {"voyage-x:m": {"provider": "voyage-x", "model_name_or_path": "m"}}}}

    assert persona.upsert_character_exemplar_embeddings("7", 3, CANDIDATES, chroma_manager=_Index(), embedding_config=unknown) == 0
    assert persona.score_exemplars_with_embeddings("calm", CANDIDATES, embedding_config=unknown) == {}
    assert len([m for m in warnings_log if "provider_request_invalid" in m]) == 2, warnings_log
